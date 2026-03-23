__global__ void simple_sync_kernel(){
    cg::thread_block cta = cg::this_thread_block();
    //...işlemler...
    cta.sync(); //Bloğun tamamını senkronize eder
}