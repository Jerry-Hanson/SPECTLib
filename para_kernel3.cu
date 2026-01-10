#include <torch/extension.h>
#include <cuda.h>
#include <cstdio> 
#include <cuda_runtime.h> 
#define BLOCK_DIM 512
#define GRID_DIM 512
#define EPS 0.000001


// kernel function 的具体实现
// 定义每一个cuda thread的计算逻辑
template <typename scalar_t>
__global__ void prj_para(
    const torch::PackedTensorAccessor<scalar_t,4,torch::RestrictPtrTraits,size_t> image,
    const torch::PackedTensorAccessor<scalar_t,4,torch::RestrictPtrTraits,size_t> mumap,
    torch::PackedTensorAccessor<scalar_t,4,torch::RestrictPtrTraits,size_t> projection,
    const scalar_t* __restrict__ views, const scalar_t* __restrict__ dets,
    const scalar_t* __restrict__ width, const scalar_t* __restrict__ height,
    const scalar_t* __restrict__ dImg, const scalar_t* __restrict__ dDet,
    const scalar_t* __restrict__ Ang0, const scalar_t* __restrict__ dAng, 
    const scalar_t* __restrict__ binshift) {
    
    //下面是信息初始化的工作,就是初始化当前 block在grid中的信息,以及处理到了哪一个channel的数据,处理到了某个数据中的哪一个view, 等等,
    //每一个block是共享的,所以数组是用来累加数据,其他数据是共享的,block中的thread都是一样的.
    __shared__ unsigned int nblocks;
    __shared__ unsigned int idxchannel;
    __shared__ unsigned int idxview;
    nblocks = ceil(*views / gridDim.y); // 每一个投影, 需要用多少个block来处理
    idxchannel = blockIdx.x % nblocks;  // 索引到当前block是**单个batch**中的第几个channel     blockIdx索引的是当前block在Grid中的位置
    idxview = idxchannel * gridDim.y + blockIdx.y; //索引当前处理的这个block从到了第几个view (在单个batch中)
    if (idxview >= *views)   return;
    idxchannel = blockIdx.x / nblocks;  //索引当前block到了总的channel中的第几个channel


    // __shared__ scalar_t prj[BLOCK_DIM];
    // __shared__ scalar_t dPoint[BLOCK_DIM];
    __shared__ scalar_t dImage;
    __shared__ scalar_t dDet_;
    // __shared__ scalar_t dPoint0;
    __shared__ double ang;
    __shared__ double PI;
    __shared__ double ang_error;
    __shared__ double cosval;
    __shared__ double sinval;
    __shared__ unsigned int dIndex0;

    PI = acos(-1.0);
    ang = idxview * *dAng + *Ang0; // 当前这个block处理的 view对应的角度
    dImage = *dImg;                // pixel size of image 
    dDet_ = *dDet;                 // pixel size of detector unit 
    ang_error = abs(ang - round(ang / PI) * PI) * 4 / PI; //当前这个angle 距离最近的(180°的倍数的角度)的角度值，并映射到 0 - 4
    cosval = cos(ang);
    sinval = sin(ang);

   
    dIndex0 = blockIdx.z * blockDim.x; // 索引到处理其中一个channel这个block中第一个detector unit的index（这个index的单位是thread）
    unsigned int tx = threadIdx.x;
    unsigned int dIndex = dIndex0 + tx;
    scalar_t threadprj = 0;  // 记录当前这个detector unit累积的投影值 
    scalar_t accumulated_mu = 0.0; //记录当前ray路径上的累计衰减

    scalar_t preBoundDetectorUnit; //当前unit的prebound投影到x轴的物理坐标. 
    scalar_t backBoundDetectorUnit; //当前unit的prebound投影到x轴的物理坐标. 
    scalar_t attenuation_factor = 1.0;

    __syncthreads();

    if (dIndex >= *dets) {
        return;
    }
    
    // if (239.5 / 360 * 2 * PI > ang  || 240.5 / 360 * 2 * PI < ang) {
    //     return;
    // }

    // if (dIndex != 200) {
    //     return;
    // }

    // if (9.5 / 360 * 2 * PI > ang  || 10.5 / 360 * 2 * PI < ang) {
    //     return;
    // }

    // if (189.5 / 360 * 2 * PI > ang  || 190.5 / 360 * 2 * PI < ang) {
    //     return;
    // }
    // ang_error = (ang - floor(ang / 2 / PI) * 2 * PI) * 4 / PI;
    // if(! (ang_error >= 2 && ang_error < 3)) {
    //     return;
    // }
    if (ang_error < 1) {
        //row first
        //初始化当前unit的prebound映射到x轴的坐标
        ang_error = (ang - floor(ang / 2 / PI) * 2 * PI) * 4 / PI;
        if (ang_error >= 3 && ang_error < 7) { // 135 - 315°
            if (dIndex < *dets) { // 从右向左为正方向
                preBoundDetectorUnit = ((dIndex - *dets / 2 + 1) * *dDet + *binshift) / cosval;
                backBoundDetectorUnit = preBoundDetectorUnit - *dDet / cosval; // 这个是当前unit的后bound投影到x轴的坐标
            }
        } else {
            if (dIndex < *dets) {
                //从左向右为正方向
                preBoundDetectorUnit = ((dIndex - *dets / 2 ) * *dDet + *binshift) / cosval;
                backBoundDetectorUnit = preBoundDetectorUnit + *dDet / cosval; // 这个是当前unit的后bound投影到x轴的坐标
            }
        }
        scalar_t i0y = 0;
        scalar_t i0x = 0;
        //定义tracing的水平和垂直位移的方向
        scalar_t dx = 0;
        scalar_t dy = 0;

        unsigned int idx_0_col = 0;
        unsigned int idx_0_row = 0;

        // if (abs(sinval) < EPS) {
        if (0) {
            //说明当前ray垂直于x轴 
            i0y = (*height / 2 - 0.5) * dImage;
            i0x = preBoundDetectorUnit;
            dx = 0;
            if (cosval < 0) {
                dy = 1;
                if (sinval > 0) {
                    dx = 1;
                } else {
                    dx = -1;
                }
            } else {
                dy = -1;
            }

        } else {
            // 分成四个扇区, 左上, 右上, 左下, 右下, 分别对应四种ray tracing的顺序,所以起始的point, (i0x, i0y)也不相同
            if (ang_error >= 0 && ang_error <= 1) {
                //ray tracing是从左上到右下, 起始点只可能在上边界和左边界. 
                //首先计算当前ray 与上边界和左边界的交点坐标. 
                //i0y是与左边界的交点坐标. 
                i0y = (cosval / sinval) * ((*width / 2) * dImage + preBoundDetectorUnit);
                // i0x是与上边界的交点坐标
                i0x = preBoundDetectorUnit + (sinval / cosval) * (0.5 - *height / 2) * dImage;
                if ((i0y < (- *height  / 2 + 0.5) * dImage) && (i0x > *width * dImage / 2)) {
                    return;
                }
                i0x = max(i0x, - *width / 2 * dImage); // i0x 不能小于 - width / 2
                i0y = min(i0y, (*height / 2- 0.5) * dImage ); // i0x 不能小于 - width / 2
                dx = 1;
                dy = 1;

                //计算i0x, 与i0y所对应的col

                idx_0_col = floor((i0x + *width / 2 * dImage) / dImage); 
                // idx_0_row = *height - floor(i0y + (*height / 2 - 0.5) * dImage) / dImage;
                idx_0_row = floor(*height/2 - i0y/dImage);

            } else if (ang_error >= 7 && ang_error < 8) {
                // ray tracing是从右上到左下,起始点在上边界和右边界 
                // i0y 是 与右边界的交点
                i0y = (cosval / sinval) * (-(*width / 2 + 1) * dImage + backBoundDetectorUnit);
                // i0x是与上边界的交点坐标
                i0x = backBoundDetectorUnit + (sinval / cosval) * (0.5 - *height / 2) * dImage;
                if ( (i0y < (- *height  / 2 + 0.5) * dImage) && (i0x < (-*width * dImage / 2)) ) {
                    return;
                }
                i0x = min(i0x, (*width / 2 - 1) * dImage); // i0x 不能大于 width / 2
                i0y = min(i0y, (*height / 2 - 0.5)* dImage ); // i0x 不能小于 - width / 2
                dx = -1;
                dy = 1;

                idx_0_col = floor((i0x + *width / 2 * dImage) / dImage); 
                // idx_0_row = *height - floor(i0y + (*height / 2 - 0.5) * dImage) / dImage;
                idx_0_row = floor(*height/2 - i0y/dImage - 0.5);

            } else if (ang_error >= 3 && ang_error < 4) {
                // ray tracing是从左下到右上,起始点在左边界和下边界
                // i0y 是 与左边界的交点
                i0y = (cosval / sinval) * ((*width / 2) * dImage + preBoundDetectorUnit);
                // i0x 是与下边界的交点
                i0x = preBoundDetectorUnit - 0.5 + (sinval / cosval) * (*height / 2 - 0.5) * dImage;
                if ( (i0y > (*height / 2 - 0.5) * dImage) && (i0x > *width * dImage / 2)) {
                    return;
                }
                i0x = max(i0x, - *width / 2 * dImage); // i0x 不能小于 - width / 2
                i0y = max(i0y, (- *height / 2 + 0.5)* dImage ); // i0x 不能小于 - width / 2
                dx = 1;
                dy = -1;

                idx_0_col = floor((i0x + *width / 2 * dImage) / dImage); 
                // idx_0_row = *height - floor(i0y + (*height / 2 - 0.5) * dImage) / dImage;
                idx_0_row = floor(*height/2 - i0y/dImage - 0.5);

            } else if (ang_error >= 4 && ang_error < 5) {
                // ray tracing是从右下到左上,起始点在右边界和下边界
                // i0y 是 右边界的交点
                i0y = (cosval / sinval) * (-(*width / 2 + 1) * dImage + backBoundDetectorUnit);
                //i0x是与下边界的交点
                i0x = backBoundDetectorUnit + (sinval / cosval) * (*height / 2 - 0.5) * dImage;
                if ( (i0y > (*height / 2 - 0.5) * dImage) && (i0x < (-*width * dImage / 2)) ) {
                    return;
                }
                i0x = min(i0x, *width / 2 * dImage - 1); // i0x 不能大于 width / 2  
                i0y = max(i0y, (- *height / 2  + 0.5)* dImage); // i0x 不能小于 - width / 2
                dx = -1;
                dy = -1;

                idx_0_col = floor((i0x + *width / 2 * dImage) / dImage); 
                // idx_0_row = *height - floor(i0y + (*height / 2 - 0.5) * dImage) / dImage;
                idx_0_row = floor(*height/2 - i0y/dImage - 0.5);


                // printf("idx_0_col : %d, idx_0_row : %d\n", idx_0_col, idx_0_row);
            }
        }   
        
        scalar_t unitWidthInX = dDet_ / abs(cosval);
        scalar_t pixelWidthInx = dImage / abs(cosval); //像素宽度在x轴的投影距离
        scalar_t prebound_x = preBoundDetectorUnit;
        scalar_t backbound_x = preBoundDetectorUnit + unitWidthInX; 
        int cur_row = idx_0_row;
        int cur_col = idx_0_col;
        int start_col = cur_col;


        //开始进行ray tracing
        if (ang_error >= 0 && ang_error < 1) {
            // 遍历所有有可能与detector unit投影相交的行. 
            while (cur_row >= 0 && cur_row < *height) {
                //保存当前行的起始行. 
                cur_col = start_col;
                //遍历当前行中所有与ray相交的列
                while(cur_col >= 0 && cur_col < *width) {
                    //计算当前像素在x轴上的投影物理坐标 
                    scalar_t pixel_left_x = (cur_col - *width / 2) * dImage;
                    scalar_t pixel_right_x = pixel_left_x + dImage;
                    scalar_t pixel_height = (*height/2 - cur_row - 0.5) * dImage;
                    
                    pixel_left_x = pixel_left_x + pixel_height * (sinval / cosval);
                    pixel_right_x = pixel_right_x + pixel_height * (sinval / cosval);
                    
                    // 如果已超过投影的后边界，结束当前行的遍历
                    if (pixel_left_x >= backbound_x) {
                        break;
                    }

                    // printf("cur_col : %d, cur_row : %d, pixel_left_x : %f, pixel_right_x : %f,pixel_height : %f\n", cur_col, cur_row, pixel_left_x, pixel_right_x, pixel_height);
                
                    //如果当前像素完全在detector unit投影之外,跳过 
                    if (pixel_right_x <= prebound_x) {
                        start_col +=dx;
                        cur_col +=dx;
                        continue;
                    }
                    
                    //计算像素与detector unit的重叠部分
                    // 计算像素与detector unit投影的重叠部分 
                    scalar_t overlap_left = max(pixel_left_x, prebound_x);
                    scalar_t overlap_right = min(pixel_right_x, backbound_x);
                    scalar_t overlap_length = overlap_right - overlap_left;
                    
                    // 根据重叠比例计算该像素的贡献
                    // scalar_t contribution = (overlap_length / unitWidthInX) * image[idxchannel][0][cur_row][cur_col];
                    scalar_t contribution = (overlap_length / dDet_) * image[idxchannel][0][cur_row][cur_col] ;
                    // printf("angle : %f, cur_row : %d, cur_col : %d, contribution: %f\n", ang, cur_row, cur_col, contribution);
                    
                    //计算射线在像素中的实际穿过距离 
                    // scalar_t ray_path_length = min(dImage / abs(sinval), overlap_length / abs(cosval));
                    scalar_t ray_path_length = overlap_length * attenuation_factor;

                    // 计算当前像素对衰减的贡献 
                    scalar_t pixel_attenuation = ray_path_length * mumap[idxchannel][0][cur_row][cur_col];
                    accumulated_mu += pixel_attenuation;

                    //根据已经累加的衰减,计算当前像素的探测改率 
                    scalar_t detection_probability = exp(-accumulated_mu + pixel_attenuation / 2);
                    
                    contribution *= detection_probability;

                    threadprj += contribution;

                    // 移动到下一列
                    cur_col +=dx;
 
                }
                // 移动到下一行
                cur_row +=dy;
                // start_col = cur_col;
            }

            projection[idxchannel][0][idxview][dIndex] = threadprj;

        } else if (ang_error < 8 && ang_error >= 7) {
            // if (dIndex != 128) {
            //     return;
            // }
            
            // printf("prebound: %f, backbound: %f, unitWidthInX: %f, pixelWidthInx: %f, i0x : %f, i0y : %f\n", prebound_x, backbound_x, unitWidthInX, pixelWidthInx, i0x, i0y);
            // printf("idx_0_row: %d, idx_0_col: %d\n", idx_0_row, idx_0_col);
            scalar_t pixel_left_x = (cur_col - *width / 2) * dImage;
            scalar_t pixel_right_x = pixel_left_x + dImage;
            scalar_t pixel_height = (*height/2 - cur_row - 0.5) * dImage;
            // printf("pixel_left_x : %f, pixel_right_x : %f, pixel_height : %f\n", pixel_left_x, pixel_right_x, pixel_height); 

            // 遍历所有有可能与detector unit投影相交的行. 
            while (cur_row >= 0 && cur_row < *height) {
                //保存当前行的起始行. 
                cur_col = start_col ;
                //遍历当前行中所有与ray相交的列
                while(cur_col >= 0 && cur_col < *width) {
                    //计算当前像素在x轴上的投影物理坐标 
                    scalar_t pixel_left_x = (cur_col - *width / 2) * dImage;
                    scalar_t pixel_right_x = pixel_left_x + dImage;
                    scalar_t pixel_height = (*height/2 - cur_row - 0.5) * dImage;
                    
                    pixel_left_x = pixel_left_x + pixel_height * (sinval / cosval);
                    pixel_right_x = pixel_right_x + pixel_height * (sinval / cosval);
                    // printf("cur_col : %d, cur_row : %d, pixel_left_x : %f, pixel_right_x : %f,pixel_height : %f, prebound_x : %f, backbound_x : %f\n", cur_col, cur_row, pixel_left_x, pixel_right_x, pixel_height);
                    
                    if (pixel_right_x <= prebound_x) {
                        break;
                    }

                    //如果当前像素完全在detector unit投影之外,跳过 
                    if (pixel_left_x >= backbound_x) {
                        start_col += dx;
                        cur_col += dx;
                        continue;
                    }
                    
                    //计算像素与detector unit的重叠部分
                    // 计算像素与detector unit投影的重叠部分
                    scalar_t overlap_left = max(pixel_left_x, prebound_x);
                    scalar_t overlap_right = min(pixel_right_x, backbound_x);
                    scalar_t overlap_length = overlap_right - overlap_left;
                    
                    // 根据重叠比例计算该像素的贡献
                    scalar_t contribution = (overlap_length / dDet_) * image[idxchannel][0][cur_row][cur_col];
                    // printf("angle : %f, cur_row : %d, cur_col : %d, contribution: %f\n", ang, cur_row, cur_col, contribution);
                    
                    //计算射线在像素中的实际穿过距离 
                    // scalar_t ray_path_length = min(dImage / abs(sinval), overlap_length / abs(cosval));
                    scalar_t ray_path_length = overlap_length * attenuation_factor;

                    // 计算当前像素对衰减的贡献 
                    scalar_t pixel_attenuation = ray_path_length * mumap[idxchannel][0][cur_row][cur_col];
                    accumulated_mu += pixel_attenuation;

                    //根据已经累加的衰减,计算当前像素的探测改率 
                    scalar_t detection_probability = exp(-accumulated_mu + pixel_attenuation / 2);
                    
                    contribution *= detection_probability;
                    
                    
                    threadprj += contribution;

                    // // 如果已超过投影的后边界，结束当前行的遍历
                    // if (pixel_right_x <= prebound_x) {
                    //     break;
                    // }
                    
                    // 移动到下一列
                    cur_col += dx;
                }
                // 移动到下一行
                cur_row += dy;
                // start_col = cur_col;
            }

            projection[idxchannel][0][idxview][dIndex] = threadprj;
        } else if (ang_error >= 3 && ang_error < 4) {
            // if (dIndex != 128) {
            //     return;
            // }
        
            // 遍历所有有可能与detector unit投影相交的行. 
            while (cur_row >= 0 && cur_row < *height) {
                //保存当前行的起始行. 
                cur_col = start_col;
                //遍历当前行中所有与ray相交的列
                while(cur_col >= 0 && cur_col < *width) {
                    //计算当前像素在x轴上的投影物理坐标 
                    scalar_t pixel_left_x = (cur_col - *width / 2) * dImage;
                    scalar_t pixel_right_x = pixel_left_x + dImage;
                    scalar_t pixel_height = (*height/2 - cur_row - 0.5) * dImage;

                    pixel_left_x = pixel_left_x + pixel_height * (sinval / cosval);
                    pixel_right_x = pixel_right_x + pixel_height * (sinval / cosval);
                    

                    
                    // 如果已超过投影的后边界，结束当前行的遍历
                    if (pixel_left_x >= backbound_x) {
                        break;
                    }

                    // printf("cur_col : %d, cur_row : %d, pixel_left_x : %f, pixel_right_x : %f,pixel_height : %f\n", cur_col, cur_row, pixel_left_x, pixel_right_x, pixel_height);
                
                    //如果当前像素完全在detector unit投影之外,跳过 
                    if (pixel_right_x <= prebound_x) {
                        start_col +=dx;
                        cur_col +=dx;
                        continue;
                    }
                    
                    //计算像素与detector unit的重叠部分
                    // 计算像素与detector unit投影的重叠部分
                    scalar_t overlap_left = max(pixel_left_x, prebound_x);
                    scalar_t overlap_right = min(pixel_right_x, backbound_x);
                    scalar_t overlap_length = overlap_right - overlap_left;
                    
                    // 根据重叠比例计算该像素的贡献
                    scalar_t contribution = (overlap_length / dDet_) * image[idxchannel][0][cur_row][cur_col];
                    // printf("angle : %f, cur_row : %d, cur_col : %d, contribution: %f\n", ang, cur_row, cur_col, contribution);
                    
                    //计算射线在像素中的实际穿过距离 
                    // scalar_t ray_path_length = min(dImage / abs(sinval), overlap_length / abs(cosval));
                    scalar_t ray_path_length = overlap_length * attenuation_factor ;


                    // 计算当前像素对衰减的贡献 
                    scalar_t pixel_attenuation = ray_path_length * mumap[idxchannel][0][cur_row][cur_col];
                    accumulated_mu += pixel_attenuation;

                    //根据已经累加的衰减,计算当前像素的探测改率 
                    scalar_t detection_probability = exp(-accumulated_mu + pixel_attenuation / 2);
                    
                    contribution *= detection_probability;
                    
                    threadprj += contribution;

                    // 移动到下一列
                    cur_col +=dx;
 
                }
                // 移动到下一行
                cur_row +=dy;
                // start_col = cur_col;
            }

            projection[idxchannel][0][idxview][dIndex] = threadprj;
        } else if (ang_error >= 4 && ang_error < 5) {
            // 遍历所有有可能与detector unit投影相交的行. 
            while (cur_row >= 0 && cur_row < *height) {
                //保存当前行的起始行. 
                cur_col = start_col ;
                //遍历当前行中所有与ray相交的列
                while(cur_col >= 0 && cur_col < *width) {
                    //计算当前像素在x轴上的投影物理坐标 
                    scalar_t pixel_left_x = (cur_col - *width / 2) * dImage;
                    scalar_t pixel_right_x = pixel_left_x + dImage;
                    scalar_t pixel_height = (*height/2 - cur_row - 0.5) * dImage;
                    
                    pixel_left_x = pixel_left_x + pixel_height * (sinval / cosval);
                    pixel_right_x = pixel_right_x + pixel_height * (sinval / cosval);
                    // printf("cur_col : %d, cur_row : %d, pixel_left_x : %f, pixel_right_x : %f,pixel_height : %f, prebound_x : %f, backbound_x : %f\n", cur_col, cur_row, pixel_left_x, pixel_right_x, pixel_height);
                    
                    if (pixel_right_x <= prebound_x) {
                        break;
                    }

                    //如果当前像素完全在detector unit投影之外,跳过 
                    if (pixel_left_x >= backbound_x) {
                        start_col += dx;
                        cur_col += dx;
                        continue;
                    }
                    
                    //计算像素与detector unit的重叠部分
                    // 计算像素与detector unit投影的重叠部分
                    scalar_t overlap_left = max(pixel_left_x, prebound_x);
                    scalar_t overlap_right = min(pixel_right_x, backbound_x);
                    scalar_t overlap_length = overlap_right - overlap_left;
                    
                    // 根据重叠比例计算该像素的贡献
                    scalar_t contribution = (overlap_length / dDet_) * image[idxchannel][0][cur_row][cur_col];
                    // printf("angle : %f, cur_row : %d, cur_col : %d, contribution: %f\n", ang, cur_row, cur_col, contribution);

                    //计算射线在像素中的实际穿过距离 
                    //这个是要修改的
                    // scalar_t ray_path_length = min(dImage / abs(sinval), overlap_length / abs(cosval));
                    scalar_t ray_path_length = overlap_length * attenuation_factor;


                    // 计算当前像素对衰减的贡献 
                    scalar_t pixel_attenuation = ray_path_length * mumap[idxchannel][0][cur_row][cur_col];
                    accumulated_mu += pixel_attenuation;

                    //根据已经累加的衰减,计算当前像素的探测改率 
                    scalar_t detection_probability = exp(-accumulated_mu + pixel_attenuation / 2);
                    
                    contribution *= detection_probability;
                    
                    threadprj += contribution;

                    // // 如果已超过投影的后边界，结束当前行的遍历
                    // if (pixel_right_x <= prebound_x) {
                    //     break;
                    // }
                    
                    // 移动到下一列
                    cur_col += dx;
                }
                // 移动到下一行
                cur_row += dy;
                // start_col = cur_col;
            }

            projection[idxchannel][0][idxview][dIndex] = threadprj;
        }
        
        // if (abs(sinval) < EPS) {
        //     printf("Channel %u, Angle=%f, dIndex = %u, i0x = %f, i0y = %f, preBoundDetectorUnit = %f, cosval = %f, sinval = %f\n", idxchannel, ang / PI * 180, dIndex, i0x, i0y, preBoundDetectorUnit, cosval, sinval);
        // }
        
        // printf("Channel %d, Angle=%f, preBoundDetectorUnit=%f, i0x=%f, i0y = %f\n", idxchannel, ang / PI * 180, preBoundDetectorUnit, i0x, i0y);

   
    } else {
        // col first 实现 - 用于射线更接近垂直方向的角度区域
        
        //初始化当前unit的prebound映射到y轴的坐标
        ang_error = (ang - floor(ang / 2 / PI) * 2 * PI) * 4 / PI;
        if (ang_error >= 3 && ang_error < 7) { // 135 - 315
            if (dIndex < *dets) { // 从下向上为正方向
                preBoundDetectorUnit = ((dIndex - *dets / 2 + 1) * *dDet + *binshift) / sinval;
                backBoundDetectorUnit = preBoundDetectorUnit - *dDet / sinval; // 后bound在y轴的投影坐标
            }
        } else { // 0 - 135, 315 - 360
            if (dIndex < *dets) { // 从上向下为正方向
                preBoundDetectorUnit = ((dIndex - *dets / 2) * *dDet + *binshift) / sinval;
                backBoundDetectorUnit = preBoundDetectorUnit + *dDet / sinval; // 后bound在y轴的投影坐标
            }
        }
        
        scalar_t unitWidthInY = dDet_ / abs(sinval);
        scalar_t pixelWidthInx = dImage / abs(sinval); //像素宽度在x轴的投影距离
        scalar_t prebound_y = preBoundDetectorUnit;
        scalar_t backbound_y = preBoundDetectorUnit + unitWidthInY; 

        scalar_t i0y = 0;
        scalar_t i0x = 0;
        //定义tracing的水平和垂直位移的方向
        scalar_t dx = 0;
        scalar_t dy = 0;
    
        unsigned int idx_0_col = 0;
        unsigned int idx_0_row = 0;
        
        // 针对abs(cosval) < EPS的特殊情况，射线接近垂直
        // TODO remove  

        

        // 处理不同扇区的射线方向和初始点
        if (ang_error >= 1 && ang_error < 2) {
            // 扇区2: 45° - 90°
            // 射线从左上到右下，但更接近垂直方向
            
            // i0x是与上边界的交点坐标
            i0x = (-sinval / cosval) * ((*height / 2) * dImage - backbound_y);
            // i0y是与左边界的交点坐标
            i0y = (cosval / sinval) * ((*width / 2 - 0.5) * dImage) + backbound_y;
            
            if ((i0x > (*width / 2 - 0.5) * dImage) && (i0y < (-*height / 2) * dImage)) {
                return;
            }
            
            i0y = min(i0y, (*height / 2) * dImage); 
            i0x = max(i0x, (-*width / 2 + 0.5) * dImage); // i0x不能小于-width/2
            
            dx = 1;
            dy = 1;
            
            // 计算初始列和行索引
            idx_0_col = floor((i0x + *width / 2 * dImage) / dImage);
            idx_0_row = floor(*height/2 - i0y/dImage);
            // idx_0_row = floor(*height/2 - i0y/dImage - 0.5);

            // printf("dIndex : %d, idx_0_col : %d, idx_0_row : %d\n", dIndex, idx_0_col, idx_0_row);
            
        } else if (ang_error >= 2 && ang_error < 3) {
            // 扇区3: 90° - 135°
            // 射线从左下到右上，
            
            // i0x是与下边界的交点坐标
            i0x = (sinval / cosval) * ((*height / 2) * dImage + prebound_y);
            // i0y是与左边界的交点坐标
            i0y = (cosval / sinval) * ((*width / 2 - 0.5) * dImage) + prebound_y;
            
            if ((i0x > (*width / 2 - 0.5) * dImage) && (i0y > (*height / 2) * dImage)) {
                return;
            }
            
            i0y = max(i0y, ( - *height / 2) * dImage); // i0y不能小于(- *height / 2 + 0.5)
            i0x = max(i0x, (-*width / 2 + 0.5) * dImage); // i0x不能小于-width/2
            
            dx = 1;
            dy = -1;
            
            // 计算初始列和行索引
            idx_0_col = floor((i0x + *width / 2 * dImage) / dImage);
            // idx_0_row = floor(*height/2 - i0y/dImage);
            idx_0_row = floor(*height/2 - i0y/dImage - 0.5);

            // printf("dIndex : %d, i0x : %f, i0y : %f, idx_0_col : %d, idx_0_row : %d\n", dIndex, i0x, i0y, idx_0_col, idx_0_row);
            
        } else if (ang_error >= 5 && ang_error < 6) {
            // 扇区6: 225° - 270°
            // 射线从右下到左上，
            
            // i0x是与下边界的交点坐标
            i0x = (sinval / cosval) * ((*height / 2) * dImage + backbound_y);

            // i0y是与右边界的交点坐标
            i0y = prebound_y - (cosval / sinval) * ((*width / 2 - 0.5) * dImage);
            
            if ((i0x < (-*width / 2 + 0.5) * dImage) && (i0y > (*height / 2) * dImage)) {
                return;
            }
            
            i0y = max(i0y, (-*height / 2) * dImage); // i0y不能小于-height/2
            i0x = min(i0x, (*width / 2 - 0.5) * dImage); // i0x不能大于width/2
            
            dx = -1;
            dy = -1;
            
            // 计算初始列和行索引
            // idx_0_col = floor((i0x + *width / 2 * dImage) / dImage);
            // // idx_0_row = floor(*height/2 - i0y/dImage);
            // idx_0_row = floor(*height/2 - i0y/dImage - 0.5);
            idx_0_col = floor((i0x + *width / 2 * dImage) / dImage);
            idx_0_row = floor(*height/2 - i0y/dImage - EPS);

            // printf("dIndex : %d, i0x : %f, i0y : %f, idx_0_col : %d, idx_0_row : %d\n", dIndex, i0x, i0y, idx_0_col, idx_0_row);
            
        } else if (ang_error >= 6 && ang_error < 7) {
            // 扇区7: 270° - 315°
            // 射线从右上到左下
            
            // i0x是与上边界的交点坐标
            i0x = (-sinval / cosval) * ((*height / 2) * dImage - prebound_y);
            // i0y是与右边界的交点坐标
            i0y = prebound_y - (cosval / sinval) * ((*width / 2 + 0.5) * dImage);
            
            if ((i0x < (-*width / 2 + 0.5) * dImage) && (i0y < (-*height / 2) * dImage)) {
                return;
            }


            i0y = min(i0y, (*height / 2) * dImage); // i0y不能大于height/2
            i0x = min(i0x, (*width / 2 - 0.5) * dImage); // i0x不能大于width/2
            
            dx = -1;
            dy = 1;
            
            // 计算初始列和行索引
            idx_0_col = floor((i0x + *width / 2 * dImage) / dImage);
            // idx_0_row = floor(*height/2 - i0y/dImage);
            idx_0_row = floor(*height/2 - i0y/dImage - 0.5);

            
            // printf("dIndex : %d, i0x : %f, i0y : %f, idx_0_col : %d, idx_0_row : %d\n", dIndex, i0x, i0y, idx_0_col, idx_0_row);

        }
        // 开始实现col-first射线追踪逻辑
        int cur_row = idx_0_row;
        int cur_col = idx_0_col;
        int start_row = cur_row;
        
        if (ang_error >= 1 && ang_error < 2) {
            // 遍历所有有可能与detector unit投影相交的列
            while (cur_col >= 0 && cur_col < *width) {
                // 保存当前列的起始行
                cur_row = start_row;
                
                // 遍历当前列中所有与ray相交的行
                while(cur_row >= 0 && cur_row < *height) {
                    // 计算当前像素在y轴上的投影物理坐标
                    scalar_t pixel_left_y = (*height/2 - cur_row - 1) * dImage;
                    scalar_t pixel_right_y = pixel_left_y + dImage;
                    scalar_t pixel_x_pos = (cur_col - *width / 2 + 0.5) * dImage;
                    
                    // 考虑射线角度影响下的y投影
                    pixel_left_y = pixel_left_y + pixel_x_pos * (cosval / sinval);
                    pixel_right_y = pixel_right_y + pixel_x_pos * (cosval / sinval);
                    

                    // 如果已超过投影的后边界，结束当前列的遍历
                    if (pixel_right_y <= prebound_y) {
                        break;
                    }
                    // printf("pixel left y : %f, pixel right y : %f\n", pixel_left_y, pixel_right_y);

                    
                    // 如果当前像素完全在detector unit投影之外，跳过
                    if (pixel_left_y >= backbound_y) {
                        start_row += dy;
                        cur_row += dy;
                        continue;
                    }
                    
                    // 计算像素与detector unit投影的重叠部分
                    scalar_t overlap_left = max(pixel_left_y, prebound_y);
                    scalar_t overlap_right = min(pixel_right_y, backbound_y);
                    scalar_t overlap_length = overlap_right - overlap_left;
                    
                    // 根据重叠比例计算该像素的贡献
                    // scalar_t contribution = (overlap_length / unitWidthInY) * image[idxchannel][0][cur_row][cur_col];
                    scalar_t contribution = (overlap_length / dDet_) * image[idxchannel][0][cur_row][cur_col];
                    
                    //计算射线在像素中的实际穿过距离 
                    // scalar_t ray_path_length = min(dImage / abs(cosval), overlap_length / abs(sinval));
                    scalar_t ray_path_length = overlap_length * attenuation_factor;

                    // 计算当前像素对衰减的贡献 
                    scalar_t pixel_attenuation = ray_path_length * mumap[idxchannel][0][cur_row][cur_col];
                    accumulated_mu += pixel_attenuation;

                    //根据已经累加的衰减,计算当前像素的探测改率 
                    scalar_t detection_probability = exp(-accumulated_mu  + pixel_attenuation / 2);
                    
                    contribution *= detection_probability;

                    threadprj += contribution;
                    
                    // 移动到下一行
                    cur_row += dy;
                }
                // 移动到下一列
                cur_col += dx;
            }
            
            projection[idxchannel][0][idxview][dIndex] = threadprj;
            
        } else if (ang_error >= 2 && ang_error < 3) {
            // 遍历所有有可能与detector unit投影相交的列
            while (cur_col >= 0 && cur_col < *width) {
                // 保存当前列的起始行
                cur_row = start_row;
                
                // 遍历当前列中所有与ray相交的行
                while(cur_row >= 0 && cur_row < *height) {
                    // 计算当前像素在y轴上的投影物理坐标
                    scalar_t pixel_left_y = (*height/2 - cur_row - 1) * dImage;
                    scalar_t pixel_right_y = pixel_left_y + dImage;
                    scalar_t pixel_x_pos = (cur_col - *width / 2 + 0.5) * dImage;
                    
                    // 考虑射线角度影响下的y投影
                    pixel_left_y = pixel_left_y + pixel_x_pos * (cosval / sinval);
                    pixel_right_y = pixel_right_y + pixel_x_pos * (cosval / sinval);
                    // printf("pixel left y : %f, pixel right y : %f\n", pixel_left_y, pixel_right_y);
                    



                    // 适应90-135度范围的边界判断
                    if (pixel_left_y >= backbound_y) {
                        break;
                    }
                    
                    if (pixel_right_y <= prebound_y) {
                        start_row += dy;
                        cur_row += dy;
                        continue;
                    }
                    
                    // 计算像素与detector unit投影的重叠部分
                    scalar_t overlap_left = max(pixel_left_y, prebound_y);
                    scalar_t overlap_right = min(pixel_right_y, backbound_y);
                    scalar_t overlap_length = overlap_right - overlap_left;
                    
                    // 根据重叠比例计算该像素的贡献
                    scalar_t contribution = (overlap_length / dDet_) * image[idxchannel][0][cur_row][cur_col];
                    // printf("angle : %f, cur_row : %d, cur_col : %d, contribution: %f\n", ang, cur_row, cur_col, contribution);
                    // 根据重叠比例计算该像素的贡献
                    
                    //计算射线在像素中的实际穿过距离 
                    // scalar_t ray_path_length = min(dImage / abs(cosval), overlap_length / abs(sinval));
                    scalar_t ray_path_length = overlap_length * attenuation_factor;

                    // 计算当前像素对衰减的贡献 
                    scalar_t pixel_attenuation = ray_path_length * mumap[idxchannel][0][cur_row][cur_col];
                    accumulated_mu += pixel_attenuation;

                    //根据已经累加的衰减,计算当前像素的探测改率 
                    scalar_t detection_probability = exp(-accumulated_mu  + pixel_attenuation / 2);
                    
                    contribution *= detection_probability;

                    threadprj += contribution;
                    
                    // 移动到下一行
                    cur_row += dy;
                }
                // 移动到下一列
                cur_col += dx;
            }
            
            projection[idxchannel][0][idxview][dIndex] = threadprj;
            
        } else if (ang_error >= 5 && ang_error < 6) {

            // 遍历所有有可能与detector unit投影相交的列
            while (cur_col >= 0 && cur_col < *width) {
                // 保存当前列的起始行
                cur_row = start_row;
                
                // 遍历当前列中所有与ray相交的行
                while(cur_row >= 0 && cur_row < *height) {
                    // 计算当前像素在y轴上的投影物理坐标
                    scalar_t pixel_left_y = (*height/2 - cur_row - 1) * dImage;
                    scalar_t pixel_right_y = pixel_left_y + dImage;
                    scalar_t pixel_x_pos = (cur_col - *width / 2 + 0.5) * dImage;
                    // printf("cur_row : %d, cur_col : %d, pixel left y : %f, pixel right y : %f\n", cur_row, cur_col, pixel_left_y, pixel_right_y);
                
                    // 考虑射线角度影响下的y投影
                    pixel_left_y = pixel_left_y + pixel_x_pos * (cosval / sinval);
                    pixel_right_y = pixel_right_y + pixel_x_pos * (cosval / sinval);
                    
                    
                    // 如果已超过投影的后边界，结束当前列的遍历
                    if (pixel_left_y >= backbound_y) {
                        break;
                    }
                    
                    
                    // 如果当前像素完全在detector unit投影之外，跳过
                    if (pixel_right_y <= prebound_y) {
                        start_row += dy;
                        cur_row += dy;
                        continue;
                    }
                    
                    // 计算像素与detector unit投影的重叠部分
                    scalar_t overlap_left = max(pixel_left_y, prebound_y);
                    scalar_t overlap_right = min(pixel_right_y, backbound_y);
                    scalar_t overlap_length = overlap_right - overlap_left;
                    
                    // 根据重叠比例计算该像素的贡献
                    scalar_t contribution = (overlap_length / dDet_) * image[idxchannel][0][cur_row][cur_col];
                    // printf("angle : %f, cur_row : %d, cur_col : %d, contribution: %f\n", ang, cur_row, cur_col, contribution);

                    // 根据重叠比例计算该像素的贡献
                    // scalar_t contribution = (overlap_length / unitWidthInY) * image[idxchannel][0][cur_row][cur_col];
                    //计算射线在像素中的实际穿过距离 
                    // scalar_t ray_path_length = min(dImage / abs(cosval), overlap_length / abs(sinval));
                    scalar_t ray_path_length = overlap_length * attenuation_factor;
                    // 计算当前像素对衰减的贡献 
                    scalar_t pixel_attenuation = ray_path_length * mumap[idxchannel][0][cur_row][cur_col] ;
                    accumulated_mu += pixel_attenuation;

                    //根据已经累加的衰减,计算当前像素的探测改率 
                    scalar_t detection_probability = exp(-accumulated_mu  + pixel_attenuation / 2);
                    
                    contribution *= detection_probability;


                    threadprj += contribution;
                    
                    // 移动到下一行
                    cur_row += dy;
                }
                // 移动到下一列
                cur_col += dx;
            }
            
            projection[idxchannel][0][idxview][dIndex] = threadprj;
            
        } else if (ang_error >= 6 && ang_error < 7) {
            
            // 遍历所有有可能与detector unit投影相交的列
            while (cur_col >= 0 && cur_col < *width) {
                // 保存当前列的起始行
                cur_row = start_row;
                
                // 遍历当前列中所有与ray相交的行
                while(cur_row >= 0 && cur_row < *height) {
                    // 计算当前像素在y轴上的投影物理坐标
                    scalar_t pixel_left_y = (*height/2 - cur_row - 1) * dImage;
                    scalar_t pixel_right_y = pixel_left_y + dImage;
                    scalar_t pixel_x_pos = (cur_col - *width / 2 + 0.5) * dImage;

                    // 考虑射线角度影响下的y投影
                    pixel_left_y = pixel_left_y + pixel_x_pos * (cosval / sinval);
                    pixel_right_y = pixel_right_y + pixel_x_pos * (cosval / sinval);
                    // printf("pixel left y : %f, pixel right y : %f\n", pixel_left_y, pixel_right_y);
                    
                    // 适应270-315度范围的边界判断
                    if (pixel_right_y <= prebound_y) {
                        break;
                    }
                    
                    if (pixel_left_y >= backbound_y) {
                        start_row += dy;
                        cur_row += dy;
                        continue;
                    }
                    
                    // 计算像素与detector unit投影的重叠部分
                    scalar_t overlap_left = max(pixel_left_y, prebound_y);
                    scalar_t overlap_right = min(pixel_right_y, backbound_y);
                    scalar_t overlap_length = overlap_right - overlap_left;
                    
                    // 根据重叠比例计算该像素的贡献
                    scalar_t contribution = (overlap_length / dDet_) * image[idxchannel][0][cur_row][cur_col];
                    
                    // 根据重叠比例计算该像素的贡献
                    
                    //计算射线在像素中的实际穿过距离 
                    // scalar_t ray_path_length = min(dImage / abs(cosval), overlap_length / abs(sinval));
                    scalar_t ray_path_length = overlap_length * attenuation_factor;

                    // 计算当前像素对衰减的贡献 
                    scalar_t pixel_attenuation = ray_path_length * mumap[idxchannel][0][cur_row][cur_col];
                    accumulated_mu += pixel_attenuation;

                    //根据已经累加的衰减,计算当前像素的探测改率 
                    scalar_t detection_probability = exp(-accumulated_mu  + pixel_attenuation / 2);
                    
                    contribution *= detection_probability;
                    
                    threadprj += contribution;
                    
                    // 移动到下一行
                    cur_row += dy;
                }
                // 移动到下一列
                cur_col += dx;
            }
            
            projection[idxchannel][0][idxview][dIndex] = threadprj;
        }
    } // 结束col-first实现
    
    
    __syncthreads();
    
}


template <typename scalar_t>
__global__ void bprj_para(
    torch::PackedTensorAccessor<scalar_t,4,torch::RestrictPtrTraits,size_t> image,
    const torch::PackedTensorAccessor<scalar_t,4,torch::RestrictPtrTraits,size_t> projection,
    const torch::PackedTensorAccessor<scalar_t,4,torch::RestrictPtrTraits,size_t> mumap,
    const scalar_t* __restrict__ views, const scalar_t* __restrict__ dets,
    const scalar_t* __restrict__ width, const scalar_t* __restrict__ height,
    const scalar_t* __restrict__ dImg, const scalar_t* __restrict__ dDet,
    const scalar_t* __restrict__ Ang0, const scalar_t* __restrict__ dAng, 
    const scalar_t* __restrict__ binshift) {

    __shared__ unsigned int nblocks;
    __shared__ unsigned int idxchannel;
    __shared__ unsigned int idxview;
    nblocks = ceil(*views / gridDim.y); // 每一个投影, 需要用多少个block来处理
    idxchannel = blockIdx.x % nblocks;  // 索引到当前block是**单个batch**中的第几个channel     blockIdx索引的是当前block在Grid中的位置
    idxview = idxchannel * gridDim.y + blockIdx.y; //索引当前处理的这个block从到了第几个view (在单个batch中)
    if (idxview >= *views)   return;
    idxchannel = blockIdx.x / nblocks;  //索引当前block到了总的channel中的第几个channel


    // __shared__ scalar_t prj[BLOCK_DIM];
    // __shared__ scalar_t dPoint[BLOCK_DIM];
    __shared__ scalar_t dImage;
    __shared__ scalar_t dDet_;
    // __shared__ scalar_t dPoint0;
    __shared__ double ang;
    __shared__ double PI;
    __shared__ double ang_error;
    __shared__ double cosval;
    __shared__ double sinval;
    __shared__ unsigned int dIndex0;
    
    PI = acos(-1.0);
    ang = idxview * *dAng + *Ang0; // 当前这个block处理的 view对应的角度
    dImage = *dImg;                // pixel size of image 
    dDet_ = *dDet;                 // pixel size of detector unit 
    ang_error = abs(ang - round(ang / PI) * PI) * 4 / PI; //当前这个angle 距离最近的(180°的倍数的角度)的角度值，并映射到 0 - 4
    cosval = cos(ang);
    sinval = sin(ang);

    dIndex0 = blockIdx.z * blockDim.x; // 索引到处理其中一个channel这个block中第一个detector unit的index（这个index的单位是thread）
    unsigned int tx = threadIdx.x;
    unsigned int dIndex = dIndex0 + tx; // 索引当时到了第几个detector unit
    scalar_t accumulated_mu = 0.0; //记录当前ray路径上的累计衰减
    scalar_t attenuation_factor = 1.0;

    scalar_t preBoundDetectorUnit; //当前unit的prebound投影到x轴的物理坐标. 
    scalar_t backBoundDetectorUnit; //当前unit的prebound投影到x轴的物理坐标. 
    __syncthreads();


    if (dIndex >= *dets) {
        return;
    }
    

    // if (6.5 / 360 * 2 * PI > ang  || 8.5 / 360 * 2 * PI < ang) {
    //     return;
    // }

    // if (dIndex != 128) {
    //     return;
    // }

    // if (idxchannel != 128) {
    //     return;
    // }
    
    

    if (ang_error < 1) {
        //row first
        //初始化当前unit的prebound映射到x轴的坐标
        ang_error = (ang - floor(ang / 2 / PI) * 2 * PI) * 4 / PI;
        if (ang_error >= 3 && ang_error < 7) { // 135 - 315°
            if (dIndex < *dets) { // 从右向左为正方向
                preBoundDetectorUnit = ((dIndex - *dets / 2 + 1) * *dDet + *binshift) / cosval;
                backBoundDetectorUnit = preBoundDetectorUnit - *dDet / cosval; // 这个是当前unit的后bound投影到x轴的坐标
            }
        } else {
            if (dIndex < *dets) {
                //从左向右为正方向
                preBoundDetectorUnit = ((dIndex - *dets / 2 ) * *dDet + *binshift) / cosval;
                backBoundDetectorUnit = preBoundDetectorUnit + *dDet / cosval; // 这个是当前unit的后bound投影到x轴的坐标
            }
        }
        //定义ray与物体有interaction的第一个point的坐标
        scalar_t i0y = 0;
        scalar_t i0x = 0;
        //定义tracing的水平和垂直位移的方向
        scalar_t dx = 0;
        scalar_t dy = 0;

        unsigned int idx_0_col = 0;
        unsigned int idx_0_row = 0;

        //初始化入射point的坐标信息，
        // 0 - 45°扇区
        if (ang_error >= 0 && ang_error <= 1) {
            i0y = (cosval / sinval) * ((*width / 2) * dImage + preBoundDetectorUnit);
                // i0x是与上边界的交点坐标
                i0x = preBoundDetectorUnit + (sinval / cosval) * (0.5 - *height / 2) * dImage;
                if ((i0y < (- *height  / 2 + 0.5) * dImage) && (i0x > *width * dImage / 2)) {
                    return;
                }
                i0x = max(i0x, - *width / 2 * dImage); // i0x 不能小于 - width / 2
                i0y = min(i0y, (*height / 2- 0.5) * dImage ); // i0x 不能小于 - width / 2
                dx = 1;
                dy = 1;

                //计算i0x, 与i0y所对应的col

                idx_0_col = floor((i0x + *width / 2 * dImage) / dImage); 
                // idx_0_row = *height - floor(i0y + (*height / 2 - 0.5) * dImage) / dImage;
                idx_0_row = floor(*height/2 - i0y/dImage);

        } else if (ang_error >= 7 && ang_error < 8) {
            // ray tracing是从右上到左下,起始点在上边界和右边界 
            // i0y 是 与右边界的交点
            i0y = (cosval / sinval) * (-(*width / 2 + 1) * dImage + backBoundDetectorUnit);
            // i0x是与上边界的交点坐标
            i0x = backBoundDetectorUnit + (sinval / cosval) * (0.5 - *height / 2) * dImage;
            if ( (i0y < (- *height  / 2 + 0.5) * dImage) && (i0x < (-*width * dImage / 2)) ) {
                return;
            }
            i0x = min(i0x, (*width / 2 - 1) * dImage); // i0x 不能大于 width / 2
            i0y = min(i0y, (*height / 2 - 0.5)* dImage ); // i0x 不能小于 - width / 2
            dx = -1;
            dy = 1;

            idx_0_col = floor((i0x + *width / 2 * dImage) / dImage); 
            // idx_0_row = *height - floor(i0y + (*height / 2 - 0.5) * dImage) / dImage;
            idx_0_row = floor(*height/2 - i0y/dImage - 0.5);

        } else if (ang_error >= 3 && ang_error < 4) {
            // ray tracing是从左下到右上,起始点在左边界和下边界
            // i0y 是 与左边界的交点
            i0y = (cosval / sinval) * ((*width / 2) * dImage + preBoundDetectorUnit);
            // i0x 是与下边界的交点
            i0x = preBoundDetectorUnit - 0.5 + (sinval / cosval) * (*height / 2 - 0.5) * dImage;
            if ( (i0y > (*height / 2 - 0.5) * dImage) && (i0x > *width * dImage / 2)) {
                return;
            }
            i0x = max(i0x, - *width / 2 * dImage); // i0x 不能小于 - width / 2
            i0y = max(i0y, (- *height / 2 + 0.5)* dImage ); // i0x 不能小于 - width / 2
            dx = 1;
            dy = -1;

            idx_0_col = floor((i0x + *width / 2 * dImage) / dImage); 
            // idx_0_row = *height - floor(i0y + (*height / 2 - 0.5) * dImage) / dImage;
            idx_0_row = floor(*height/2 - i0y/dImage - 0.5);

        } else if (ang_error >= 4 && ang_error < 5) {
            // ray tracing是从右下到左上,起始点在右边界和下边界
            // i0y 是 右边界的交点
            i0y = (cosval / sinval) * (-(*width / 2 + 1) * dImage + backBoundDetectorUnit);
            //i0x是与下边界的交点
            i0x = backBoundDetectorUnit + (sinval / cosval) * (*height / 2 - 0.5) * dImage;
            if ( (i0y > (*height / 2 - 0.5) * dImage) && (i0x < (-*width * dImage / 2)) ) {
                return;
            }
            i0x = min(i0x, *width / 2 * dImage - 1); // i0x 不能大于 width / 2  
            i0y = max(i0y, (- *height / 2  + 0.5)* dImage); // i0x 不能小于 - width / 2
            dx = -1;
            dy = -1;

            idx_0_col = floor((i0x + *width / 2 * dImage) / dImage); 
            // idx_0_row = *height - floor(i0y + (*height / 2 - 0.5) * dImage) / dImage;
            idx_0_row = floor(*height/2 - i0y/dImage - 0.5);


            // printf("idx_0_col : %d, idx_0_row : %d\n", idx_0_col, idx_0_row);
        }

        // start ray tracing 
        scalar_t unitWidthInX = dDet_ / abs(cosval);
        scalar_t pixelWidthInx = dImage / abs(cosval); //像素宽度在x轴的投影距离
        scalar_t prebound_x = preBoundDetectorUnit;
        scalar_t backbound_x = preBoundDetectorUnit + unitWidthInX; 
        int cur_row = idx_0_row;
        int cur_col = idx_0_col;
        int start_col = cur_col;


        if (ang_error >= 0 && ang_error < 1) {
            // 遍历所有有可能与detector unit投影相交的行. 
            while (cur_row >= 0 && cur_row < *height) {
                //保存当前行的起始行. 
                cur_col = start_col;
                //遍历当前行中所有与ray相交的列
                while(cur_col >= 0 && cur_col < *width) {
                    //计算当前像素在x轴上的投影物理坐标 
                    scalar_t pixel_left_x = (cur_col - *width / 2) * dImage;
                    scalar_t pixel_right_x = pixel_left_x + dImage;
                    scalar_t pixel_height = (*height/2 - cur_row - 0.5) * dImage;
                    
                    pixel_left_x = pixel_left_x + pixel_height * (sinval / cosval);
                    pixel_right_x = pixel_right_x + pixel_height * (sinval / cosval);
                    
                    // 如果已超过投影的后边界，结束当前行的遍历
                    if (pixel_left_x >= backbound_x) {
                        break;
                    }

                    // printf("cur_col : %d, cur_row : %d, pixel_left_x : %f, pixel_right_x : %f,pixel_height : %f\n", cur_col, cur_row, pixel_left_x, pixel_right_x, pixel_height);
                
                    //如果当前像素完全在detector unit投影之外,跳过 
                    if (pixel_right_x <= prebound_x) {
                        start_col +=dx;
                        cur_col +=dx;
                        continue;
                    }
                    
                    //计算像素与detector unit的重叠部分
                    // 计算像素与detector unit投影的重叠部分
                    scalar_t overlap_left = max(pixel_left_x, prebound_x);
                    scalar_t overlap_right = min(pixel_right_x, backbound_x);
                    scalar_t overlap_length = overlap_right - overlap_left;
                    
                    // 根据重叠比例计算该像素的贡献
                    scalar_t contribution = (overlap_length / dDet_) * projection[idxchannel][0][idxview][dIndex];
                    // printf("overlap_length : %f, projection : %f, contribution : %f\n",overlap_length, contribution, projection[idxchannel][0][idxview][dIndex]);
                    //计算射线在像素中的实际穿过距离 
                    // scalar_t ray_path_length = overlap_length / abs(cosval);
                    scalar_t ray_path_length = overlap_length * attenuation_factor;

                    // 计算当前像素对衰减的贡献 
                    // scalar_t pixel_attenuation = ray_path_length * mumap[idxchannel][0][cur_row][cur_col];
                    scalar_t pixel_attenuation = overlap_length * mumap[idxchannel][0][cur_row][cur_col];
                    accumulated_mu = accumulated_mu + pixel_attenuation;

                    //根据已经累加的衰减,计算当前像素的探测改率 
                    scalar_t detection_probability = exp(-accumulated_mu + pixel_attenuation / 2);
                    // printf("dIndex : %d, cur_col : %d, cur_row : %d, contribution : %f, mu : %f, length : %f, accumulated_mu : %f, pixel_attenuation : %f, detection_probability : %f\n", dIndex, cur_col, cur_row, contribution, mumap[idxchannel][0][cur_row][cur_col], ray_path_length,accumulated_mu , pixel_attenuation, detection_probability);

                    
                    contribution *= detection_probability;
                    //避免访问冲突
                    atomicAdd(&(image[idxchannel][0][cur_row][cur_col]), contribution);

                    // 移动到下一列
                    cur_col +=dx;
 
                }
                // 移动到下一行
                cur_row +=dy;
                // start_col = cur_col;
            }

        } else if (ang_error < 8 && ang_error >= 7) {
            scalar_t pixel_left_x = (cur_col - *width / 2) * dImage;
            scalar_t pixel_right_x = pixel_left_x + dImage;
            scalar_t pixel_height = (*height/2 - cur_row - 0.5) * dImage;
            
            // 遍历所有有可能与detector unit投影相交的行. 
            while (cur_row >= 0 && cur_row < *height) {
                //保存当前行的起始行. 
                cur_col = start_col;
                //遍历当前行中所有与ray相交的列
                while(cur_col >= 0 && cur_col < *width) {
                    //计算当前像素在x轴上的投影物理坐标 
                    scalar_t pixel_left_x = (cur_col - *width / 2) * dImage;
                    scalar_t pixel_right_x = pixel_left_x + dImage;
                    scalar_t pixel_height = (*height/2 - cur_row - 0.5) * dImage;
                    
                    pixel_left_x = pixel_left_x + pixel_height * (sinval / cosval);
                    pixel_right_x = pixel_right_x + pixel_height * (sinval / cosval);
                    // printf("cur_col : %d, cur_row : %d, pixel_left_x : %f, pixel_right_x : %f,pixel_height : %f, prebound_x : %f, backbound_x : %f\n", cur_col, cur_row, pixel_left_x, pixel_right_x, pixel_height);
                    
                    if (pixel_right_x <= prebound_x) {
                        break;
                    }

                    //如果当前像素完全在detector unit投影之外,跳过 
                    if (pixel_left_x >= backbound_x) {
                        start_col += dx;
                        cur_col += dx;
                        continue;
                    }
                    
                    //计算像素与detector unit的重叠部分
                    // 计算像素与detector unit投影的重叠部分
                    scalar_t overlap_left = max(pixel_left_x, prebound_x);
                    scalar_t overlap_right = min(pixel_right_x, backbound_x);
                    scalar_t overlap_length = overlap_right - overlap_left;
                    
                    // 根据重叠比例计算该像素的贡献
                    scalar_t contribution = (overlap_length / dDet_) * projection[idxchannel][0][idxview][dIndex];
                    //计算射线在像素中的实际穿过距离 
                    // scalar_t ray_path_length = min(dImage / abs(sinval), overlap_length / abs(cosval));
                    scalar_t ray_path_length = overlap_length * attenuation_factor;

                    // 计算当前像素对衰减的贡献 
                    scalar_t pixel_attenuation = overlap_length * mumap[idxchannel][0][cur_row][cur_col] ;
                    accumulated_mu += pixel_attenuation;

                    //根据已经累加的衰减,计算当前像素的探测改率 
                    scalar_t detection_probability = exp(-accumulated_mu + pixel_attenuation / 2);
                    
                    contribution *= detection_probability;
                    //避免访问冲突
                    atomicAdd(&(image[idxchannel][0][cur_row][cur_col]), contribution);
                    
                    
                    // 移动到下一列
                    cur_col += dx;
                }
                // 移动到下一行
                cur_row += dy;
            }

        } else if (ang_error >= 3 && ang_error < 4) {
            // if (dIndex != 128) {
            //     return;
            // }
        
            // 遍历所有有可能与detector unit投影相交的行. 
            while (cur_row >= 0 && cur_row < *height) {
                //保存当前行的起始行. 
                cur_col = start_col;
                //遍历当前行中所有与ray相交的列
                while(cur_col >= 0 && cur_col < *width) {
                    //计算当前像素在x轴上的投影物理坐标 
                    scalar_t pixel_left_x = (cur_col - *width / 2) * dImage;
                    scalar_t pixel_right_x = pixel_left_x + dImage;
                    scalar_t pixel_height = (*height/2 - cur_row - 0.5) * dImage;

                    pixel_left_x = pixel_left_x + pixel_height * (sinval / cosval);
                    pixel_right_x = pixel_right_x + pixel_height * (sinval / cosval);
                    

                    
                    // 如果已超过投影的后边界，结束当前行的遍历
                    if (pixel_left_x >= backbound_x) {
                        break;
                    }

                    // printf("cur_col : %d, cur_row : %d, pixel_left_x : %f, pixel_right_x : %f,pixel_height : %f\n", cur_col, cur_row, pixel_left_x, pixel_right_x, pixel_height);
                
                    //如果当前像素完全在detector unit投影之外,跳过 
                    if (pixel_right_x <= prebound_x) {
                        start_col +=dx;
                        cur_col +=dx;
                        continue;
                    }
                    
                    //计算像素与detector unit的重叠部分
                    // 计算像素与detector unit投影的重叠部分
                    scalar_t overlap_left = max(pixel_left_x, prebound_x);
                    scalar_t overlap_right = min(pixel_right_x, backbound_x);
                    scalar_t overlap_length = overlap_right - overlap_left;
                    
                    // 根据重叠比例计算该像素的贡献
                    scalar_t contribution = (overlap_length / dDet_) * projection[idxchannel][0][idxview][dIndex];
                    //计算射线在像素中的实际穿过距离 
                    // scalar_t ray_path_length = min(dImage / abs(sinval), overlap_length / abs(cosval));
                    scalar_t ray_path_length = overlap_length * attenuation_factor;

                    // 计算当前像素对衰减的贡献 
                    scalar_t pixel_attenuation = overlap_length * mumap[idxchannel][0][cur_row][cur_col];
                    accumulated_mu += pixel_attenuation;

                    //根据已经累加的衰减,计算当前像素的探测改率 
                    scalar_t detection_probability = exp(-accumulated_mu + pixel_attenuation / 2);
                    
                    contribution *= detection_probability;
                    //避免访问冲突
                    atomicAdd(&(image[idxchannel][0][cur_row][cur_col]), contribution);

                    // 移动到下一列
                    cur_col +=dx;
 
                }
                // 移动到下一行
                cur_row +=dy;
                // start_col = cur_col;
            }

        } else if (ang_error >= 4 && ang_error < 5) {
            // 遍历所有有可能与detector unit投影相交的行. 
            while (cur_row >= 0 && cur_row < *height) {
                //保存当前行的起始行. 
                cur_col = start_col ;
                //遍历当前行中所有与ray相交的列
                while(cur_col >= 0 && cur_col < *width) {
                    //计算当前像素在x轴上的投影物理坐标 
                    scalar_t pixel_left_x = (cur_col - *width / 2) * dImage;
                    scalar_t pixel_right_x = pixel_left_x + dImage;
                    scalar_t pixel_height = (*height/2 - cur_row - 0.5) * dImage;
                    
                    pixel_left_x = pixel_left_x + pixel_height * (sinval / cosval);
                    pixel_right_x = pixel_right_x + pixel_height * (sinval / cosval);
                    // printf("cur_col : %d, cur_row : %d, pixel_left_x : %f, pixel_right_x : %f,pixel_height : %f, prebound_x : %f, backbound_x : %f\n", cur_col, cur_row, pixel_left_x, pixel_right_x, pixel_height);
                    
                    if (pixel_right_x <= prebound_x) {
                        break;
                    }

                    //如果当前像素完全在detector unit投影之外,跳过 
                    if (pixel_left_x >= backbound_x) {
                        start_col += dx;
                        cur_col += dx;
                        continue;
                    }
                    
                    //计算像素与detector unit的重叠部分
                    // 计算像素与detector unit投影的重叠部分
                    scalar_t overlap_left = max(pixel_left_x, prebound_x);
                    scalar_t overlap_right = min(pixel_right_x, backbound_x);
                    scalar_t overlap_length = overlap_right - overlap_left;
                    
                    // 根据重叠比例计算该像素的贡献
                    scalar_t contribution = (overlap_length / dDet_) * projection[idxchannel][0][idxview][dIndex];
                    //计算射线在像素中的实际穿过距离 
                    // scalar_t ray_path_length = min(dImage / abs(sinval), overlap_length / abs(cosval));
                    scalar_t ray_path_length = overlap_length * attenuation_factor;

                    // 计算当前像素对衰减的贡献 
                    scalar_t pixel_attenuation = overlap_length * mumap[idxchannel][0][cur_row][cur_col];
                    accumulated_mu += pixel_attenuation;

                    //根据已经累加的衰减,计算当前像素的探测改率 
                    scalar_t detection_probability = exp(-accumulated_mu + pixel_attenuation / 2);
                    
                    contribution *= detection_probability;
                    //避免访问冲突
                    atomicAdd(&(image[idxchannel][0][cur_row][cur_col]), contribution);

                  
                    // 移动到下一列
                    cur_col += dx;
                }
                // 移动到下一行
                cur_row += dy;
            }

        }
    } else {
        // col first 实现 - 用于射线更接近垂直方向的角度区域
        
        //初始化当前unit的prebound映射到y轴的坐标
        ang_error = (ang - floor(ang / 2 / PI) * 2 * PI) * 4 / PI;
        if (ang_error >= 3 && ang_error < 7) { // 135 - 315
            if (dIndex < *dets) { // 从下向上为正方向
                preBoundDetectorUnit = ((dIndex - *dets / 2 + 1) * *dDet + *binshift) / sinval;
                backBoundDetectorUnit = preBoundDetectorUnit - *dDet / sinval; // 后bound在y轴的投影坐标
            }
        } else { // 0 - 135, 315 - 360
            if (dIndex < *dets) { // 从上向下为正方向
                preBoundDetectorUnit = ((dIndex - *dets / 2) * *dDet + *binshift) / sinval;
                backBoundDetectorUnit = preBoundDetectorUnit + *dDet / sinval; // 后bound在y轴的投影坐标
            }
        }
        
        scalar_t unitWidthInY = dDet_ / abs(sinval);
        scalar_t pixelWidthInx = dImage / abs(sinval); //像素宽度在x轴的投影距离
        scalar_t prebound_y = preBoundDetectorUnit;
        scalar_t backbound_y = preBoundDetectorUnit + unitWidthInY; 

        scalar_t i0y = 0;
        scalar_t i0x = 0;
        //定义tracing的水平和垂直位移的方向
        scalar_t dx = 0;
        scalar_t dy = 0;
    
        unsigned int idx_0_col = 0;
        unsigned int idx_0_row = 0;

        // 处理不同扇区的射线方向和初始点
        if (ang_error >= 1 && ang_error < 2) {
            // 扇区2: 45° - 90°
            // 射线从左上到右下，但更接近垂直方向
            
            // i0x是与上边界的交点坐标
            i0x = (-sinval / cosval) * ((*height / 2) * dImage - backbound_y);
            // i0y是与左边界的交点坐标
            i0y = (cosval / sinval) * ((*width / 2 - 0.5) * dImage) + backbound_y;
            
            if ((i0x > (*width / 2 - 0.5) * dImage) && (i0y < (-*height / 2) * dImage)) {
                return;
            }
            
            i0y = min(i0y, (*height / 2) * dImage); 
            i0x = max(i0x, (-*width / 2 + 0.5) * dImage); // i0x不能小于-width/2
            
            dx = 1;
            dy = 1;
            
            // 计算初始列和行索引
            idx_0_col = floor((i0x + *width / 2 * dImage) / dImage);
            idx_0_row = floor(*height/2 - i0y/dImage);
            // idx_0_row = floor(*height/2 - i0y/dImage - 0.5);

            // printf("dIndex : %d, idx_0_col : %d, idx_0_row : %d\n", dIndex, idx_0_col, idx_0_row);
            
        } else if (ang_error >= 2 && ang_error < 3) {
            // 扇区3: 90° - 135°
            // 射线从左下到右上，
            
            // i0x是与下边界的交点坐标
            i0x = (sinval / cosval) * ((*height / 2) * dImage + prebound_y);
            // i0y是与左边界的交点坐标
            i0y = (cosval / sinval) * ((*width / 2 - 0.5) * dImage) + prebound_y;
            
            if ((i0x > (*width / 2 - 0.5) * dImage) && (i0y > (*height / 2) * dImage)) {
                return;
            }
            
            i0y = max(i0y, ( - *height / 2) * dImage); // i0y不能小于(- *height / 2 + 0.5)
            i0x = max(i0x, (-*width / 2 + 0.5) * dImage); // i0x不能小于-width/2
            
            dx = 1;
            dy = -1;
            
            // 计算初始列和行索引
            idx_0_col = floor((i0x + *width / 2 * dImage) / dImage);
            // idx_0_row = floor(*height/2 - i0y/dImage);
            idx_0_row = floor(*height/2 - i0y/dImage - 0.5);

            // printf("dIndex : %d, i0x : %f, i0y : %f, idx_0_col : %d, idx_0_row : %d\n", dIndex, i0x, i0y, idx_0_col, idx_0_row);
            
        } else if (ang_error >= 5 && ang_error < 6) {
            // 扇区6: 225° - 270°
            // 射线从右下到左上，
            
            // i0x是与下边界的交点坐标
            i0x = (sinval / cosval) * ((*height / 2) * dImage + backbound_y);

            // i0y是与右边界的交点坐标
            i0y = prebound_y - (cosval / sinval) * ((*width / 2 - 0.5) * dImage);
            
            if ((i0x < (-*width / 2 + 0.5) * dImage) && (i0y > (*height / 2) * dImage)) {
                return;
            }
            
            i0y = max(i0y, (-*height / 2) * dImage); // i0y不能小于-height/2
            i0x = min(i0x, (*width / 2 - 0.5) * dImage); // i0x不能大于width/2
            
            dx = -1;
            dy = -1;
            
            // 计算初始列和行索引
            // idx_0_col = floor((i0x + *width / 2 * dImage) / dImage);
            // // idx_0_row = floor(*height/2 - i0y/dImage);
            // idx_0_row = floor(*height/2 - i0y/dImage - 0.5);
            idx_0_col = floor((i0x + *width / 2 * dImage) / dImage);
            idx_0_row = floor(*height/2 - i0y/dImage - EPS);

            // printf("dIndex : %d, i0x : %f, i0y : %f, idx_0_col : %d, idx_0_row : %d\n", dIndex, i0x, i0y, idx_0_col, idx_0_row);
            
        } else if (ang_error >= 6 && ang_error < 7) {
            // 扇区7: 270° - 315°
            // 射线从右上到左下
            
            // i0x是与上边界的交点坐标
            i0x = (-sinval / cosval) * ((*height / 2) * dImage - prebound_y);
            // i0y是与右边界的交点坐标
            i0y = prebound_y - (cosval / sinval) * ((*width / 2 + 0.5) * dImage);
            
            if ((i0x < (-*width / 2 + 0.5) * dImage) && (i0y < (-*height / 2) * dImage)) {
                return;
            }


            i0y = min(i0y, (*height / 2) * dImage); // i0y不能大于height/2
            i0x = min(i0x, (*width / 2 - 0.5) * dImage); // i0x不能大于width/2
            
            dx = -1;
            dy = 1;
            
            // 计算初始列和行索引
            idx_0_col = floor((i0x + *width / 2 * dImage) / dImage);
            // idx_0_row = floor(*height/2 - i0y/dImage);
            idx_0_row = floor(*height/2 - i0y/dImage - 0.5);
        }

        // 开始实现col-first射线追踪逻辑
        int cur_row = idx_0_row;
        int cur_col = idx_0_col;
        int start_row = cur_row;

        if (ang_error >= 1 && ang_error < 2) {
            // 遍历所有有可能与detector unit投影相交的列
            while (cur_col >= 0 && cur_col < *width) {
                // 保存当前列的起始行
                cur_row = start_row;
                
                // 遍历当前列中所有与ray相交的行
                while(cur_row >= 0 && cur_row < *height) {
                    // 计算当前像素在y轴上的投影物理坐标
                    scalar_t pixel_left_y = (*height/2 - cur_row - 1) * dImage;
                    scalar_t pixel_right_y = pixel_left_y + dImage;
                    scalar_t pixel_x_pos = (cur_col - *width / 2 + 0.5) * dImage;
                    
                    // 考虑射线角度影响下的y投影
                    pixel_left_y = pixel_left_y + pixel_x_pos * (cosval / sinval);
                    pixel_right_y = pixel_right_y + pixel_x_pos * (cosval / sinval);
                    

                    // 如果已超过投影的后边界，结束当前列的遍历
                    if (pixel_right_y <= prebound_y) {
                        break;
                    }
                    // printf("pixel left y : %f, pixel right y : %f\n", pixel_left_y, pixel_right_y);

                    
                    // 如果当前像素完全在detector unit投影之外，跳过
                    if (pixel_left_y >= backbound_y) {
                        start_row += dy;
                        cur_row += dy;
                        continue;
                    }
                    
                    // 计算像素与detector unit投影的重叠部分
                    scalar_t overlap_left = max(pixel_left_y, prebound_y);
                    scalar_t overlap_right = min(pixel_right_y, backbound_y);
                    scalar_t overlap_length = overlap_right - overlap_left;
                    
                    // 根据重叠比例计算该像素的贡献
                    scalar_t contribution = (overlap_length / dDet_) * projection[idxchannel][0][idxview][dIndex];
                    //计算射线在像素中的实际穿过距离 
                    // scalar_t ray_path_length = min(dImage / abs(sinval), overlap_length / abs(cosval));
                    scalar_t ray_path_length = overlap_length * attenuation_factor;

                    // 计算当前像素对衰减的贡献 
                    scalar_t pixel_attenuation = overlap_length * mumap[idxchannel][0][cur_row][cur_col];
                    accumulated_mu += pixel_attenuation;

                    //根据已经累加的衰减,计算当前像素的探测改率 
                    scalar_t detection_probability = exp(-accumulated_mu  + pixel_attenuation / 2);
                    
                    contribution *= detection_probability;
                    //避免访问冲突
                    atomicAdd(&(image[idxchannel][0][cur_row][cur_col]), contribution);
                    
                    // 移动到下一行
                    cur_row += dy;
                }
                // 移动到下一列
                cur_col += dx;
            }
            
            
        } else if (ang_error >= 2 && ang_error < 3) {
            // 遍历所有有可能与detector unit投影相交的列
            while (cur_col >= 0 && cur_col < *width) {
                // 保存当前列的起始行
                cur_row = start_row;
                
                // 遍历当前列中所有与ray相交的行
                while(cur_row >= 0 && cur_row < *height) {
                    // 计算当前像素在y轴上的投影物理坐标
                    scalar_t pixel_left_y = (*height/2 - cur_row - 1) * dImage;
                    scalar_t pixel_right_y = pixel_left_y + dImage;
                    scalar_t pixel_x_pos = (cur_col - *width / 2 + 0.5) * dImage;
                    
                    // 考虑射线角度影响下的y投影
                    pixel_left_y = pixel_left_y + pixel_x_pos * (cosval / sinval);
                    pixel_right_y = pixel_right_y + pixel_x_pos * (cosval / sinval);
                    // printf("pixel left y : %f, pixel right y : %f\n", pixel_left_y, pixel_right_y);
                    



                    // 适应90-135度范围的边界判断
                    if (pixel_left_y >= backbound_y) {
                        break;
                    }
                    
                    if (pixel_right_y <= prebound_y) {
                        start_row += dy;
                        cur_row += dy;
                        continue;
                    }
                    
                    // 计算像素与detector unit投影的重叠部分
                    scalar_t overlap_left = max(pixel_left_y, prebound_y);
                    scalar_t overlap_right = min(pixel_right_y, backbound_y);
                    scalar_t overlap_length = overlap_right - overlap_left;
                    
                    // 根据重叠比例计算该像素的贡献
                    scalar_t contribution = (overlap_length / dDet_) * projection[idxchannel][0][idxview][dIndex];
                    //计算射线在像素中的实际穿过距离 
                    // scalar_t ray_path_length = min(dImage / abs(sinval), overlap_length / abs(cosval));
                    scalar_t ray_path_length = overlap_length * attenuation_factor;

                    // 计算当前像素对衰减的贡献 
                    scalar_t pixel_attenuation = overlap_length * mumap[idxchannel][0][cur_row][cur_col] ;
                    accumulated_mu += pixel_attenuation;

                    //根据已经累加的衰减,计算当前像素的探测改率 
                    scalar_t detection_probability = exp(-accumulated_mu + pixel_attenuation / 2);
                    
                    contribution *= detection_probability;
                    //避免访问冲突
                    atomicAdd(&(image[idxchannel][0][cur_row][cur_col]), contribution);
                    
                    // 移动到下一行
                    cur_row += dy;
                }
                // 移动到下一列
                cur_col += dx;
            }
            
        } else if (ang_error >= 5 && ang_error < 6) {

            // 遍历所有有可能与detector unit投影相交的列
            while (cur_col >= 0 && cur_col < *width) {
                // 保存当前列的起始行
                cur_row = start_row;
                
                // 遍历当前列中所有与ray相交的行
                while(cur_row >= 0 && cur_row < *height) {
                    // 计算当前像素在y轴上的投影物理坐标
                    scalar_t pixel_left_y = (*height/2 - cur_row - 1) * dImage;
                    scalar_t pixel_right_y = pixel_left_y + dImage;
                    scalar_t pixel_x_pos = (cur_col - *width / 2 + 0.5) * dImage;
                    // printf("cur_row : %d, cur_col : %d, pixel left y : %f, pixel right y : %f\n", cur_row, cur_col, pixel_left_y, pixel_right_y);
                
                    // 考虑射线角度影响下的y投影
                    pixel_left_y = pixel_left_y + pixel_x_pos * (cosval / sinval);
                    pixel_right_y = pixel_right_y + pixel_x_pos * (cosval / sinval);
                    
                    
                    // 如果已超过投影的后边界，结束当前列的遍历
                    if (pixel_left_y >= backbound_y) {
                        break;
                    }
                    
                    
                    // 如果当前像素完全在detector unit投影之外，跳过
                    if (pixel_right_y <= prebound_y) {
                        start_row += dy;
                        cur_row += dy;
                        continue;
                    }
                    
                    // 计算像素与detector unit投影的重叠部分
                    scalar_t overlap_left = max(pixel_left_y, prebound_y);
                    scalar_t overlap_right = min(pixel_right_y, backbound_y);
                    scalar_t overlap_length = overlap_right - overlap_left;
                    
                    // 根据重叠比例计算该像素的贡献
                    scalar_t contribution = (overlap_length / dDet_) * projection[idxchannel][0][idxview][dIndex];
                    //计算射线在像素中的实际穿过距离 
                    // scalar_t ray_path_length = min(dImage / abs(sinval), overlap_length / abs(cosval));
                    scalar_t ray_path_length = overlap_length * attenuation_factor;

                    // 计算当前像素对衰减的贡献 
                    scalar_t pixel_attenuation = overlap_length * mumap[idxchannel][0][cur_row][cur_col] ;
                    accumulated_mu += pixel_attenuation;

                    //根据已经累加的衰减,计算当前像素的探测改率 
                    scalar_t detection_probability = exp(-accumulated_mu + pixel_attenuation / 2);
                    
                    contribution *= detection_probability;
                    //避免访问冲突
                    atomicAdd(&(image[idxchannel][0][cur_row][cur_col]), contribution);
                    
                    // 移动到下一行
                    cur_row += dy;
                }
                // 移动到下一列
                cur_col += dx;
            }
            
            
        } else if (ang_error >= 6 && ang_error < 7) {
            
            // 遍历所有有可能与detector unit投影相交的列
            while (cur_col >= 0 && cur_col < *width) {
                // 保存当前列的起始行
                cur_row = start_row;
                
                // 遍历当前列中所有与ray相交的行
                while(cur_row >= 0 && cur_row < *height) {
                    // 计算当前像素在y轴上的投影物理坐标
                    scalar_t pixel_left_y = (*height/2 - cur_row - 1) * dImage;
                    scalar_t pixel_right_y = pixel_left_y + dImage;
                    scalar_t pixel_x_pos = (cur_col - *width / 2 + 0.5) * dImage;

                    // 考虑射线角度影响下的y投影
                    pixel_left_y = pixel_left_y + pixel_x_pos * (cosval / sinval);
                    pixel_right_y = pixel_right_y + pixel_x_pos * (cosval / sinval);
                    // printf("pixel left y : %f, pixel right y : %f\n", pixel_left_y, pixel_right_y);
                    
                    // 适应270-315度范围的边界判断
                    if (pixel_right_y <= prebound_y) {
                        break;
                    }
                    
                    if (pixel_left_y >= backbound_y) {
                        start_row += dy;
                        cur_row += dy;
                        continue;
                    }
                    
                    // 计算像素与detector unit投影的重叠部分
                    scalar_t overlap_left = max(pixel_left_y, prebound_y);
                    scalar_t overlap_right = min(pixel_right_y, backbound_y);
                    scalar_t overlap_length = overlap_right - overlap_left;
                    
                    // 根据重叠比例计算该像素的贡献
                    scalar_t contribution = (overlap_length / dDet_) * projection[idxchannel][0][idxview][dIndex];
                    //计算射线在像素中的实际穿过距离 
                    // scalar_t ray_path_length = min(dImage / abs(sinval), overlap_length / abs(cosval));
                    scalar_t ray_path_length = overlap_length * attenuation_factor;

                    // 计算当前像素对衰减的贡献 
                    scalar_t pixel_attenuation = overlap_length * mumap[idxchannel][0][cur_row][cur_col] ;
                    accumulated_mu += pixel_attenuation;

                    //根据已经累加的衰减,计算当前像素的探测改率 
                    scalar_t detection_probability = exp(-accumulated_mu + pixel_attenuation / 2);
                    
                    contribution *= detection_probability;
                    //避免访问冲突
                    atomicAdd(&(image[idxchannel][0][cur_row][cur_col]), contribution);
                    
                    // 移动到下一行
                    cur_row += dy;
                }
                // 移动到下一列
                cur_col += dx;
            }
            
        }
    }

    __syncthreads();
}

//调用kernel function的接口
torch::Tensor prj_para_cuda(torch::Tensor image, torch::Tensor mumap, torch::Tensor options) {
    cudaSetDevice(image.device().index());
    cudaSetDevice(mumap.device().index());

    auto views = options[0];    // view number  512
    auto dets = options[1];     // detector number  512
    auto width = options[2];    // width of image   256
    auto height = options[3];   // height of image  256
    auto dImg = options[4];     // pixel's phsical length 0.006641 
    auto dDet = options[5];     // detector unit's phsical length 0.0072
    auto Ang0 = options[6];     // 0 起始角度
    auto dAng = options[7];     // 弧度制，每一个相邻view之间的step angle  0.012268
    auto binshift = options[8]; // 0 

    const int channels = static_cast<int>(image.size(0)); // n_batch 维度

    // 开辟一个存储projection的空间
    auto projection = torch::empty({channels, 1, views.item<int>(), dets.item<int>()}, image.options()); //(channels(batch_size), 1, view_number, detector_number) 
    
    int nblocksx = ceil(views.item<float>() / GRID_DIM) * channels;  //  blockIdx.x 所有 channel 的 block 总数
    int nblocksy = min(views.item<int>(), GRID_DIM); // blockIdx.y 代表每个block中有多少个view
    int nblocksz = ceil(dets.item<float>() / BLOCK_DIM); // 处理每个detector unit的block总数
    const dim3 blocks(nblocksx, nblocksy, nblocksz);


    //每一个block代表 一个角度的detector, 每一个cuda core 计算每一个dector unit
    //blocks 变量定义的block的维度,也就是一个grid中block的排列方式. 
    //BLOCK_DIM 代表一个block中cuda core的排列方式 
    
    AT_DISPATCH_FLOATING_TYPES(image.type(), "para_projection", ([&] {
        prj_para<scalar_t><<<blocks, BLOCK_DIM>>>(
            image.packed_accessor<scalar_t,4,torch::RestrictPtrTraits,size_t>(),
            mumap.packed_accessor<scalar_t,4,torch::RestrictPtrTraits,size_t>(),
            projection.packed_accessor<scalar_t,4,torch::RestrictPtrTraits,size_t>(),
            views.data<scalar_t>(), dets.data<scalar_t>(), width.data<scalar_t>(),
            height.data<scalar_t>(), dImg.data<scalar_t>(), dDet.data<scalar_t>(),
            Ang0.data<scalar_t>(), dAng.data<scalar_t>(), binshift.data<scalar_t>()
        );
    }));
    cudaDeviceSynchronize();

    fflush(stdout);
    return projection;
}

torch::Tensor bprj_para_cuda(torch::Tensor projection, torch::Tensor mumap, torch::Tensor options) {
    cudaSetDevice(projection.device().index());
    cudaSetDevice(mumap.device().index());

    auto views = options[0];
    auto dets = options[1];
    auto width = options[2];
    auto height = options[3];
    auto dImg = options[4];
    auto dDet = options[5];
    auto Ang0 = options[6];
    auto dAng = options[7];
    auto binshift = options[8];
    const int channels = static_cast<int>(projection.size(0));
    auto image = torch::zeros({channels, 1, height.item<int>(), width.item<int>()}, projection.options());
    
    int nblocksx = ceil(views.item<float>() / GRID_DIM) * channels;
    int nblocksy = min(views.item<int>(), GRID_DIM);
    int nblocksz = ceil(dets.item<float>() / BLOCK_DIM);
    // Gird 的三个维度分别代表channel， views, dets
    const dim3 blocks(nblocksx, nblocksy, nblocksz);

    AT_DISPATCH_FLOATING_TYPES(projection.type(), "para_backprojection", ([&] {
        bprj_para<scalar_t><<<blocks, BLOCK_DIM>>>(
            image.packed_accessor<scalar_t,4,torch::RestrictPtrTraits,size_t>(),
            projection.packed_accessor<scalar_t,4,torch::RestrictPtrTraits,size_t>(),
            mumap.packed_accessor<scalar_t,4,torch::RestrictPtrTraits,size_t>(),
            views.data<scalar_t>(), dets.data<scalar_t>(), width.data<scalar_t>(),
            height.data<scalar_t>(), dImg.data<scalar_t>(), dDet.data<scalar_t>(),
            Ang0.data<scalar_t>(), dAng.data<scalar_t>(), binshift.data<scalar_t>()
        );
    }));

    cudaDeviceSynchronize();

    fflush(stdout);
    return image;
}