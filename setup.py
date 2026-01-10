'''
Author: Qiulei Yao
Date: 2025-04-18 14:34:21
LastEditTime: 2025-04-19 15:38:31
FilePath: /yaoqiulei/cuda_project/myctlib/setup.py
Description: 
Software:VSCode,env:
'''
from setuptools import setup 
from torch.utils.cpp_extension import CUDAExtension, BuildExtension 
import os 
import glob 

# index all the file and include dir 
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
include_dirs = [os.path.join(ROOT_DIR,  "include")]
sources = glob.glob('*.cpp') + glob.glob("*.cu")

setup(
    name = "myctlib", 
    version = "1.0", 
    author = "Qiulei Yao", 
    ext_modules = [
        CUDAExtension(
            name = "myctlib", 
            sources = sources, 
            include_dirs = include_dirs, 
            extra_cuda_cflags=['-G','-g']  
            
            # extra_compile_args = {'cxx': ['-02'], 
            #                       'nvcc': ['-02']}    # code optimization
        )
    ], 
    cmdclass = {
        "build_ext":BuildExtension
    }
)
