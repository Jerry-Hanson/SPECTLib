# SPECTLib
A lib of SPECT projector and back-projector supporting Attenuation Modeling based on PyTorch.

This code is based on [CTLIB](https://github.com/xiawj-hub/CTLIB).

Coded with distance driven method [1, 2].

## Installation
The following is the step-by-step instruction to install this lib using conda

Create Conda environment
```
conda create -n spectlib
```
Enter the enviroment and install pytorch
```
conda activate spectlib
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
```
Notice: Usually the cudatoolkit installed from nvidia channel will provide the complier. But if you install the previous pytorch version using earlier cudatoolkit which is not from nvidia channel, the cudatoolkit may not include the complier. The later installation will report the error that can't find nvcc. If so, you need install the lib of cudatoolkit-dev as follows:
```
conda install cudatoolkit-dev -c conda-forge
```
Move to the the directory of this lib, and then compile and install
```
python setup.py install
```

## TODOs
- [ ] Add API doc.

- [ ] Add PSF modeling.

- [ ] Opitmize kernel function, improve runtime efficiency.  

---

[1] B. De Man and S. Basu, “Distance-driven projection and backprojection,”
in IEEE Nucl. Sci. Symp. Conf. Record, vol. 3, 2002, pp. 1477–80.

[2] B. De Man and S. Basu, “Distance-driven projection and backprojection in three dimensions,”
Phys. Med. Biol., vol. 49, no. 11, p. 2463, 2004.
