#include "moe_core.h"
#include "moe_assets.h"
#include "hip/hip_ext.h"
#include "hip_kernels/moe_fc2_gemm.h"
#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <utility>

namespace ftrain
{
namespace moe
{
namespace
{

struct __attribute__((packed)) FC2Arguments
{
    const void *input;
    const void *weight;
    const int *gather_index;
    void *output;
    const int *rank_signals;
    const int *tile_info;
    uint32_t problem_count;
    uint32_t n_dim;
    uint32_t k_dim;
    uint32_t topk;
    uint32_t rank;
    uint32_t signal_value;
    uint32_t epilogue_mode;
    uint32_t chunk_size_n;
    uint32_t num_done_groups;
    uint32_t group_major;
    const int *sorted_token_ids;
    int *chunk_done_counts;
    int *chunk_done_flags;
};

static_assert(sizeof(FC2Arguments) == 112);

struct FC2Module
{
    hipModule_t module = nullptr;
    hipFunction_t function = nullptr;
};

hipFunction_t get_fc2_function(bool weight_nk)
{
    int device = 0;
    CUDA_CHECK(hipGetDevice(&device));
    const char *override_path = std::getenv(
        weight_nk ? "FTRAIN_MOE_FC2_NK_ASM" : "FTRAIN_MOE_FC2_ASM");
    const char *package_dir = std::getenv("FTRAIN_MOE_RS_ASM_DIR_GFX936");
    const std::string kernel_name = weight_nk ? "ftrain_moe_rs_nt" : "ftrain_moe_rs_nn";
    const std::string filename = kernel_name + ".co";
    std::string path;
    if (override_path != nullptr && *override_path != '\0')
    {
        path = override_path;
    }
    else
    {
        if (package_dir != nullptr && *package_dir != '\0')
        {
            path = std::string(package_dir) + "/" + filename;
        }
        else
        {
            path = ::ftrain::moe::assets::resolveCodeObject(filename);
        }
    }
    static std::mutex mutex;
    static std::map<std::pair<int, std::string>, FC2Module> modules;
    std::lock_guard<std::mutex> guard(mutex);
    auto &module = modules[{device, path}];
    if (module.function == nullptr)
    {
        hipDeviceProp_t properties{};
        CUDA_CHECK(hipGetDeviceProperties(&properties, device));
        FTRAIN_CHECK(std::string(properties.gcnArchName).find("gfx936") == 0)
            << "FC2 dedicated ASM currently supports gfx936 only";
        CUDA_CHECK(::ftrain::moe::assets::loadCodeObject(&module.module, path));
        CUDA_CHECK(hipModuleGetFunction(&module.function,
                                        module.module,
                                        kernel_name.c_str()));
    }
    return module.function;
}

using fc2_u32x4 = uint32_t __attribute__((ext_vector_type(4)));

template <bool Pow2Vpr>
__global__ void fc2_pack_input_kernel(const uint4 *__restrict__ input,
                                      fc2_u32x4 *__restrict__ packed_input,
                                      const int *__restrict__ gather_index,
                                      const int *__restrict__ tile_info,
                                      int sorted_capacity,
                                      int problem_count,
                                      int input_rows,
                                      int vectors_per_row,
                                      int vpr_shift)
{
    int active_rows = sorted_capacity;
    if (tile_info != nullptr && problem_count > 0)
    {
        const int *last_tile = tile_info + (problem_count - 1) * 5;
        const int tile_end = last_tile[1] + last_tile[2];
        if (tile_end > 0 && tile_end < active_rows)
        {
            active_rows = tile_end;
        }
    }
    const int64_t elements =
        static_cast<int64_t>(active_rows) * vectors_per_row;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    const int mask = vectors_per_row - 1;
    for (int64_t index =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < elements;
         index += stride)
    {
        const int row = Pow2Vpr
            ? static_cast<int>(index >> vpr_shift)
            : static_cast<int>(index / vectors_per_row);
        const int column = Pow2Vpr
            ? static_cast<int>(index & mask)
            : static_cast<int>(index % vectors_per_row);
        const int source_row = gather_index[row];
        const uint4 v =
            (source_row >= 0 && source_row < input_rows)
                ? input[static_cast<int64_t>(source_row) * vectors_per_row +
                        column]
                : make_uint4(0, 0, 0, 0);
        __builtin_nontemporal_store(
            fc2_u32x4{v.x, v.y, v.z, v.w}, packed_input + index);
    }
}

__global__ void fc2_build_contract_kernel(const int *__restrict__ tile_info,
                                          int *__restrict__ contract,
                                          int problem_count,
                                          int *__restrict__ chunk_done_flags,
                                          int *__restrict__ chunk_done_counts,
                                          int num_done_groups,
                                          int *__restrict__ signal_buffer,
                                          int signal_words)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < problem_count)
    {
        const int *tile = tile_info + tid * 5;
        contract[tid] = tile[0];
        contract[problem_count + tid] = tile[1];
        contract[2 * problem_count + tid] = -1;
        contract[3 * problem_count + tid] = -1;
        contract[4 * problem_count + tid] = tile[2];
    }
    if (blockIdx.x == 0)
    {
        for (int i = threadIdx.x; i < num_done_groups; i += blockDim.x)
        {
            if (chunk_done_flags != nullptr)
            {
                chunk_done_flags[i] = 0;
            }
            if (chunk_done_counts != nullptr)
            {
                chunk_done_counts[i] = 0;
            }
        }
        if (signal_buffer != nullptr)
        {
            for (int i = threadIdx.x; i < signal_words; i += blockDim.x)
            {
                signal_buffer[i] = 0;
            }
        }
    }
}

} // namespace

void moe_fc2_build_contract_and_reset(const int *rank_tile_info,
                                      int *contract_tile_info,
                                      int problem_count,
                                      int *chunk_done_flags,
                                      int *chunk_done_counts,
                                      int num_done_groups,
                                      int *signal_buffer,
                                      int signal_words,
                                      hipStream_t stream)
{
    const int blocks = std::max(1, (problem_count + 255) / 256);
    hipLaunchKernelGGL(fc2_build_contract_kernel,
                       dim3(blocks),
                       dim3(256),
                       0,
                       stream,
                       rank_tile_info,
                       contract_tile_info,
                       problem_count,
                       chunk_done_flags,
                       chunk_done_counts,
                       num_done_groups,
                       signal_buffer,
                       signal_words);
    CUDA_CHECK(hipGetLastError());
}

void moe_fc2_pack_input(const void *input,
                        void *packed_input,
                        const int *sorted_gather_index,
                        const int *rank_tile_info,
                        int sorted_capacity,
                        int input_rows,
                        int k_dim,
                        int problem_count,
                        hipStream_t stream)
{
    FTRAIN_CHECK(k_dim > 0 && k_dim % 8 == 0);
    if (sorted_capacity <= 0 || problem_count <= 0)
    {
        return;
    }
    const int vectors_per_row = k_dim / 8;
    const int64_t elements =
        static_cast<int64_t>(sorted_capacity) * vectors_per_row;
    const int blocks =
        static_cast<int>(std::min<int64_t>((elements + 255) / 256, 4096));
    if ((vectors_per_row & (vectors_per_row - 1)) == 0)
    {
        const int vpr_shift = __builtin_ctz(vectors_per_row);
        hipLaunchKernelGGL((fc2_pack_input_kernel<true>),
                           dim3(blocks),
                           dim3(256),
                           0,
                           stream,
                           static_cast<const uint4 *>(input),
                           static_cast<fc2_u32x4 *>(packed_input),
                           sorted_gather_index,
                           rank_tile_info,
                           sorted_capacity,
                           problem_count,
                           input_rows,
                           vectors_per_row,
                           vpr_shift);
    }
    else
    {
        hipLaunchKernelGGL((fc2_pack_input_kernel<false>),
                           dim3(blocks),
                           dim3(256),
                           0,
                           stream,
                           static_cast<const uint4 *>(input),
                           static_cast<fc2_u32x4 *>(packed_input),
                           sorted_gather_index,
                           rank_tile_info,
                           sorted_capacity,
                           problem_count,
                           input_rows,
                           vectors_per_row,
                           0);
    }
    CUDA_CHECK(hipGetLastError());
}

void moe_fc2_prepare_input(const void *input,
                           void *packed_input,
                           const int *sorted_gather_index,
                           const int *rank_tile_info,
                           int *contract_tile_info,
                           int sorted_capacity,
                           int input_rows,
                           int k_dim,
                           int problem_count,
                           hipStream_t stream)
{
    moe_fc2_pack_input(input,
                       packed_input,
                       sorted_gather_index,
                       rank_tile_info,
                       sorted_capacity,
                       input_rows,
                       k_dim,
                       problem_count,
                       stream);
    moe_fc2_build_contract_and_reset(rank_tile_info,
                                     contract_tile_info,
                                     problem_count,
                                     nullptr,
                                     nullptr,
                                     0,
                                     nullptr,
                                     0,
                                     stream);
}

void moe_fc2_gemm_forward(const void *packed_input,
                          const void *weight,
                          const int *sorted_token_ids,
                          const int *contract_tile_info,
                          void *output,
                          int *chunk_done_counts,
                          int *chunk_done_flags,
                          int problem_count,
                          int output_rows,
                          int n_dim,
                          int k_dim,
                          int chunk_size_n,
                          int num_done_groups,
                          hipStream_t stream,
                          bool weight_nk,
                          bool chunk_major_output)
{
    FTRAIN_CHECK(problem_count > 0 && n_dim > 0 && n_dim % 256 == 0);
    FTRAIN_CHECK(k_dim > 0 && k_dim % 16 == 0);
    FTRAIN_CHECK(!weight_nk || k_dim % 64 == 0)
        << "FC2 NK dedicated GEMM requires K divisible by 64";
    FTRAIN_CHECK(chunk_size_n > 0 && chunk_size_n % 256 == 0);
    FC2Arguments arguments{};
    arguments.input = packed_input;
    arguments.weight = weight;
    arguments.output = output;
    arguments.tile_info = contract_tile_info;
    arguments.problem_count = problem_count;
    arguments.n_dim = n_dim;
    arguments.k_dim = k_dim;
    arguments.topk = 1;
    arguments.rank = static_cast<uint32_t>(output_rows);
    arguments.signal_value = 1;
    arguments.epilogue_mode = 1;
    arguments.chunk_size_n = chunk_size_n;
    arguments.num_done_groups = num_done_groups;
    const bool use_chunk_major = chunk_major_output && num_done_groups > 0;
    arguments.group_major = num_done_groups > 0 ? 1 : 0;
    const uint64_t total_output_bytes =
        static_cast<uint64_t>(output_rows) * static_cast<uint64_t>(n_dim) * 2;
    const uint64_t slab_output_bytes = use_chunk_major
        ? static_cast<uint64_t>(output_rows) * static_cast<uint64_t>(chunk_size_n) * 2
        : total_output_bytes;
    const char *buffer_store = std::getenv("FTRAIN_MOE_FC2_BUFFER_STORE");
    if (slab_output_bytes <= UINT32_MAX &&
        (buffer_store == nullptr || std::string(buffer_store) != "0"))
    {
        arguments.group_major |= 2;
    }
    if (use_chunk_major)
    {
        arguments.group_major |= 4;
    }
    const char *no_slc_env = std::getenv("FTRAIN_MOE_FC2_BUFFER_STORE_NO_SLC");
    const bool default_no_slc = (!weight_nk && n_dim >= 16384) || (weight_nk && total_output_bytes > UINT32_MAX);
    const bool use_no_slc = (no_slc_env != nullptr && *no_slc_env != '\0')
        ? (no_slc_env[0] != '0' && no_slc_env[0] != 'f' && no_slc_env[0] != 'F')
        : default_no_slc;
    if (use_no_slc && (arguments.group_major & 2) != 0)
    {
        arguments.group_major |= 8;
    }
    arguments.sorted_token_ids = sorted_token_ids;
    arguments.chunk_done_counts = chunk_done_counts;
    arguments.chunk_done_flags = chunk_done_flags;
    size_t argument_size = sizeof(arguments);
    void *config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                      &arguments,
                      HIP_LAUNCH_PARAM_BUFFER_SIZE,
                      &argument_size,
                      HIP_LAUNCH_PARAM_END};
    const uint32_t grid_x =
        num_done_groups > 0 ? chunk_size_n / 256 : n_dim / 256;
    const uint32_t grid_y = num_done_groups > 0
                                ? problem_count * num_done_groups
                                : ((problem_count + 7) / 8) * 8;
    const uint32_t block_size = weight_nk ? 768 : 512;
    CUDA_CHECK(hipExtModuleLaunchKernel(get_fc2_function(weight_nk),
                                        grid_x * block_size,
                                        grid_y,
                                        1,
                                        block_size,
                                        1,
                                        1,
                                        0,
                                        stream,
                                        nullptr,
                                        config,
                                        0,
                                        0,
                                        0));
}

} // namespace moe
} // namespace ftrain
