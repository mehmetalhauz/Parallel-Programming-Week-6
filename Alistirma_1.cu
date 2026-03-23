#include <cooperative_groups.h>

// Cooperative Groups isim alanını kısaltalım
namespace cg = cooperative_groups;

__global__ void warp_reduction_kernel(int *d_data, int *d_result) {
    // 1. Mevcut thread bloğunu tanımla
    cg::thread_block block = cg::this_thread_block();

    // 2. 32 thread'lik bir warp grubu (tile) oluştur
    // Bu yapı donanımsal warp seviyesinde senkronizasyon ve iletişim sağlar
    cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(block);

    // Her thread'in kendine has 'val' tam sayısı (Örn: diziden okunan değer)
    int val = d_data[threadIdx.x];

    // 3. Paralel Toplama (Reduction) Döngüsü
    // Tile içindeki thread'ler arası veri değişimi (shuffle) yapılır
    for (int i = tile32.size() / 2; i > 0; i /= 2) {
        // shfl_down ile 'i' kadar uzaklıktaki thread'den değeri al ve topla
        val += tile32.shfl_down(val, i);
    }

    // 4. Sonucu Yazma
    // Sadece grubun ilk thread'i (lane 0) nihai toplamı saklar
    if (tile32.thread_rank() == 0) {
        *d_result = val;
    }
}