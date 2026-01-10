/*
 * @Author: Qiulei Yao
 * @Date: 2025-04-18 14:34:21
 * @LastEditTime: 2025-04-24 20:14:48
 * @FilePath: /yaoqiulei/cuda_project/myctlib/myctlib.cpp
 * @Description: 
 * Software:VSCode,env:
 */
#include "para_cuda.h"
#include <torch/extension.h>

#define CHECK_CUDA(x) AT_ASSERTM(x.type().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) AT_ASSERTM(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

#define Fan_Equal_Distance 0
#define Fan_Equal_Angle 1
#define Para 2

torch::Tensor projection(torch::Tensor image, torch::Tensor mumap, torch::Tensor options) {
  CHECK_INPUT(image);
  CHECK_INPUT(mumap);
  CHECK_INPUT(options);
  int scan_type = options[static_cast<int>(options.size(0))-1].item<int>();
  if (scan_type == Fan_Equal_Distance){
    exit(0);
    // return prj_para_cuda(image, options);
  } else if (scan_type == Fan_Equal_Angle) {
    exit(0);
  } else if (scan_type == Para) {
    return prj_para_cuda(image,mumap, options);
  } else {
    exit(0);
  }
}

torch::Tensor backprojection(torch::Tensor projection,torch::Tensor mumap, torch::Tensor options) {
  CHECK_INPUT(projection);
  CHECK_INPUT(options);
  int scan_type = options[static_cast<int>(options.size(0))-1].item<int>();
  if (scan_type == Fan_Equal_Distance){
    exit(0);
  } else if (scan_type == Fan_Equal_Angle) {
    exit(0);
  } else if (scan_type == Para) {
    return bprj_para_cuda(projection,mumap, options);
  } else {
    exit(0);
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("projection", &projection, "SPECT projection w/ Attenuation(CUDA)");
  // m.def("projection_t", &projection_t, "Transpose of CT projection (CUDA)");
  // m.def("backprojection_t", &backprojection_t, "Transpose of backprojection (CUDA)");
  m.def("backprojection", &backprojection, "SPECT backprojection w/ Attenuation (CUDA)");
  // m.def("backprojection_sv", &backprojection_sv, "CT backprojection single view (CUDA)");
  // m.def("fbp", &fbp, "CT filtered backprojection with RL filter (CUDA)");
  // m.def("laplacian", &laplacian, "Graph Laplacian computation (CUDA)");
}
