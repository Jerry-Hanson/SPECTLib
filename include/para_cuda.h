/*
 * @Author: Qiulei Yao
 * @Date: 2025-04-18 14:34:22
 * @LastEditTime: 2025-04-24 20:14:39
 * @FilePath: /yaoqiulei/cuda_project/myctlib/include/para_cuda.h
 * @Description: 
 * Software:VSCode,env:
 */
#pragma once 
#include <torch/extension.h> 

torch::Tensor prj_para_cuda(torch::Tensor image, torch::Tensor mumap, torch::Tensor options);
// torch::Tensor prj_para_cuda(torch::Tensor image, torch::Tensor options);

torch::Tensor bprj_para_cuda(torch::Tensor projection,torch::Tensor mumap, torch::Tensor options);
