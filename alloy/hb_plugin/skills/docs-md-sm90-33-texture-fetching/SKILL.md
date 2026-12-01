---
name: docs-md-sm90-33-texture-fetching
description: "CUDA C++ Programming Guide: Texture Fetching (vendor documentation for NVIDIA sm90 (PTX and CUDA C++))."
when: "when you need CUDA C++ Programming Guide: Texture Fetching while writing a kernel for NVIDIA sm90 (PTX and CUDA C++)."
---

# Chapter 19. Texture Fetching

**Warning:** This document has been replaced by a new CUDA Programming Guide. The information in this document should be considered legacy, and this document is no longer being updated as of CUDA 13.0. Please refer to the CUDA Programming Guide for up-to-date information on CUDA.

This section gives the formula used to compute the value returned by the texture functions of _Texture Functions_ depending on the various attributes of the texture object (see _Texture and Surface Memory_ ).

The texture bound to the texture object is represented as an array _T_ of

- _N_ texels for a one-dimensional texture,

- _N x M_ texels for a two-dimensional texture,

- _N x M x L_ texels for a three-dimensional texture.

It is fetched using non-normalized texture coordinates _x_ , _y_ , and _z_ , or the normalized texture coordinates _x/N_ , _y/M_ , and _z/L_ as described in _Texture Memory_ . In this section, the coordinates are assumed to be in the valid range. _Texture Memory_ explained how out-of-range coordinates are remapped to the valid range based on the addressing mode.

## 19.1. Nearest-Point Sampling

In this filtering mode, the value returned by the texture fetch is

- _tex(x)=T[i]_ for a one-dimensional texture,

- _tex(x,y)=T[i,j]_ for a two-dimensional texture,

- _tex(x,y,z)=T[i,j,k]_ for a three-dimensional texture,

where _i=floor(x)_ , _j=floor(y)_ , and _k=floor(z)_ .

Figure 36 illustrates nearest-point sampling for a one-dimensional texture with _N=4_ .

For integer textures, the value returned by the texture fetch can be optionally remapped to [0.0, 1.0] (see _Texture Memory_ ).

**479**

**CUDA C++ Programming Guide, Release 13.4**



Figure 36: Nearest-Point Sampling Filtering Mode

## 19.2. Linear Filtering

In this filtering mode, which is only available for floating-point textures, the value returned by the texture fetch is

- _tex_ ( _x_ ) = (1 _− α_ ) _T_ [ _i_ ] + _αT_ [ _i_ + 1] for a one-dimensional texture,

- _tex_ ( _x_ ) = (1 _− α_ ) _T_ [ _i_ ] + _αT_ [ _i_ + 1] for a one-dimensional texture,

- _tex_ ( _x, y_ ) = (1 _− α_ )(1 _− β_ ) _T_ [ _i, j_ ] + _α_ (1 _− β_ ) _T_ [ _i_ + 1 _, j_ ] + (1 _− α_ ) _βT_ [ _i, j_ + 1] + _αβT_ [ _i_ + 1 _, j_ + 1] for a two-dimensional texture,

- _tex_ ( _x, y, z_ ) =

(1 _− α_ )(1 _− β_ )(1 _− γ_ ) _T_ [ _i, j, k_ ] + _α_ (1 _− β_ )(1 _− γ_ ) _T_ [ _i_ + 1 _, j, k_ ]+

(1 _− α_ ) _β_ (1 _− γ_ ) _T_ [ _i, j_ + 1 _, k_ ] + _αβ_ (1 _− γ_ ) _T_ [ _i_ + 1 _, j_ + 1 _, k_ ]+

(1 _− α_ )(1 _− β_ ) _γT_ [ _i, j, k_ + 1] + _α_ (1 _− β_ ) _γT_ [ _i_ + 1 _, j, k_ + 1]+ (1 _− α_ ) _βγT_ [ _i, j_ + 1 _, k_ + 1] + _αβγT_ [ _i_ + 1 _, j_ + 1 _, k_ + 1] for a three-dimensional texture,

where:

- _i_ = _floor_ ( _x B_ ) _∗, α_ = _frac_ ( _x B_ ) _∗, ∗x B_ = _x −_ 0 _._ 5 _,_

- _j_ = _floor_ ( _y B_ ) _∗, β_ = _frac_ ( _y B_ ) _∗, ∗y B_ = _y −_ 0 _._ 5 _,_

- _k_ = _floor_ ( _z B_ ) _∗, γ_ = _frac_ ( _z B_ ) _∗, ∗z B_ = _z −_ 0 _._ 5 _,_

_α_ , _β_ , and _γ_ are stored in 9-bit fixed point format with 8 bits of fractional value (so 1.0 is exactly represented).

Figure 37 illustrates linear filtering of a one-dimensional texture with _N=4_ .

**19. Texture Fetching**

**480**

**CUDA C++ Programming Guide, Release 13.4**



Figure 37: Linear Filtering Mode

## 19.3. Table Lookup

A table lookup _TL(x)_ where _x_ spans the interval _[0,R]_ can be implemented as _TL(x)=tex((N-1)/R)x+0.5)_ in order to ensure that _TL(0)=T[0]_ and _TL(R)=T[N-1]_ .

Figure 38 illustrates the use of texture filtering to implement a table lookup with _R=4_ or _R=1_ from a one-dimensional texture with _N=4_ .



Figure 38: One-Dimensional Table Lookup Using Linear Filtering

**19.3. Table Lookup**

**481**

**CUDA C++ Programming Guide, Release 13.4**

**19. Texture Fetching**

**482**
