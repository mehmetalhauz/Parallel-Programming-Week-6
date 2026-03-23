__global__ void warp_reduce_kernel(int *data) {
    auto block = cg::this_thread_block();
    auto tile32 = cg::tiled_partition<32>(block); //32'lik alt grup oluşturur

    int val = data[threadIdx.x];
    //Grup içindeki tüm değerleri topla (Donanım hızlandırmalı)
    int sum = cg::reduce(tile32, val, cg::plus<int>());

    if (tile32.thread_rank() == 0){
        //Her warp'ın ilk thread'i sonucu kaydeder
        data[blockIdx.x] = sum;
    }
}