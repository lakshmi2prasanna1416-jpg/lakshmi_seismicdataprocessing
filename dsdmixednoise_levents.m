% Demo for an advanced median filter (AMF) for improving the signal-to-noise ratio of seismological datasets

% Script to plot Figures 13 and 14

%  Copyright (C) Oboue et al., 2022

%  This program is free software: you can redistribute it and/or modify
%  it under the terms of the GNU General Public License as published
%  by the Free Software Foundation, either version 3 of the License, or
%  any later version.

%  This program is distributed in the hope that it will be useful,
%  but WITHOUT ANY WARRANTY; without even the implied warranty of
%  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
%  GNU General Public License for more details: http://www.gnu.org/licenses/

%  References

%  Oboue et al., 2022
%  Huang, G., M. Bai, Q. Zhao, W. Chen, and Y. Chen, 2021, Erratic noise suppression using iterative structure-oriented space-varying median filtering with sparsity constraint, Geophysical Prospecting, 69, 101-121.
%  Chen, Y., S. Zu, Y. Wang, and X. Chen, 2020, Deblending of simultaneous-source data using a structure-oriented space varying median filter, Geophysical Journal International, 222, 1805�1�723.
%  Zhao, Q., Q. Du, X. Gong, and Y. Chen, 2018, Signal-preserving erratic noise attenuation via iterative robust sparsity-promoting filter, IEEE Transactions on Geoscience and Remote Sensing, 56, 1558-0644.
%-------------------------------------------------------------------------
clc;clear;close all;
%% addpath
addpath('../amf_data/');
addpath('../amfsrcs/');
addpath('../seistr/');
%% Generate the clean synthetic data (dc) including linear events

dcl=amf_levents(200);dcl=amf_scale(dcl);

[n1,n2]=size(dcl);

mask=rand(1,n2);
mask(logical(mask<0.9))=0;
mask(logical(mask>=0.9))=1;

err_n=zeros(size(dcl));
for i=1:n1
    randn('state',123456+i);
    err_n(i,:)=0.5*randn(1,n2).*mask;
end

randn('state',201920);
ran_n=0.1*randn(n1,n2);

dnl=dcl+err_n+ran_n;
dinl=dnl;

dt=0.004;
t=[0:n1-1]*dt; 
x=[1:n2];
%%  Denosing using the BP method
% Parameter tuning for the BP method

dt=0.0005; % sampling
flo=0;     % Low frequency in band, default is 0
fhi=251;   % High frequency in band, default is Nyquist
nplo=6;    % number of poles for low cutoff
nphi=7;    % number of poles for high cutoff
phase=0;   % y: minimum phase, n: zero phase
verb=0;    % verbosity flag

tic
d_bp1=amf_bp(dinl,dt,flo,fhi,nplo,nphi,phase,verb);
toc
%% Denoising using the SOSVMF method

niter=5;                      % number of nonlinear iterations
liter=20;                     % liter: number of linear iterations (in divn)
order1=2;                     % order: accuracy order
eps_dv=0.01;                  % eps_dv: eps for divn  (default: 0.01)
eps_cg=1;                     % eps_cg: eps for CG    (default: 1)
tol_cg=0.000001;              % tol_cg: tolerence for CG (default: 0.000001)
rect(1)=11;                   % rect:  smoothing radius (ndim*1)
rect(2)=5;                    % "      "        "
rect(3)=1;                    % "      "        "
verb=1;                       % verbosity flag

adj=0;                        % adjoint flag
add=0;                        % adding flag
ns=4;                         % spray radius
order2=2;                     % PWD order
eps=0.01;                     % regularization (default:0.01);
ndn=n1*n2;                    % size of dn (n1*n2)
nds=n1*n2;                    % size of ds (n1*n2)
type_mf=1;                    % 0 (MF) or 1 (SVMF)
ifsmooth=0;                   % 1 (if smooth) or 0 (only MF)

tic
d_sosvmf1=amf_sosvmf(dinl,niter,liter,order1,eps_dv,eps_cg,tol_cg,rect,verb,adj,add,n1,n2,ns,order2,eps,ndn,nds,type_mf,ifsmooth);
toc
%% Denoising using the dip filter in FK domain method

w=0.0001;                     % half width (in percentage) of the cone filter (i.e., w*nk=nwidth)

tic
d_fk1=dinl-amf_fk_dip(dinl,w);
toc
%% Denoising using curvelet method

dinl=dnl;
d_est=dinl;

c1=1;                % Type of the transform(0: complex-valued curvelets,1: real-valued curvelets)
c2=1;                % Chooses one of two possibilities for the coefficients at the finest level(1: curvelets,2: wavelets)
c3=3;                % Thresholding parameter (alpha)
niter1=10;           % Number of iteration

tic
d_ct1=amf_ct(dinl,d_est,n1,n2,c1,c2,c3,niter1);
toc
%% AMF method
par.dt=0.0005; % sampling
par.flo=0;     % Low frequency in band, default is 0
par.fhi=251;   % High frequency in band, default is Nyquist
par.nplo=6;    % number of poles for low cutoff
par.nphi=7;    % number of poles for high cutoff
par.phase=0;   % y: minimum phase, n: zero phase
par.verb0=0;   % verbosity flag
%
par.niter=5;                      % number of nonlinear iterations
par.liter=20;                     % liter: number of linear iterations (in divn)
par.order1=2;                     % order: accuracy order
par.eps_dv=0.01;                  % eps_dv: eps for divn  (default: 0.01)
par.eps_cg=1;                     % eps_cg: eps for CG    (default: 1)
par.tol_cg=0.000001;              % tol_cg: tolerence for CG (default: 0.000001)
par.rect(1)=11;                   % rect:  smoothing radius (ndim*1)
par.rect(2)=5;                    % "      "        "
par.rect(3)=1;                    % "      "        "
par.verb1=1;                      % verbosity flag

par.adj=0;                        % adjoint flag
par.add=0;                        % adding flag
par.ns=4;                         % spray radius
par.order2=2;                     % PWD order
par.eps=0.01;                     % regularization (default:0.01);
par.ndn=n1*n2;                    % size of dn (n1*n2)
par.nds=n1*n2;                    % size of ds (n1*n2)
par.type_mf=1;                    % 0 (MF) or 1 (SVMF)
par.ifsmooth=0;                   % 1 (if smooth) or 0 (only MF)
% 
par.w=0.0;               % half width (in percentage) of the cone filter (i.e., w*nk=nwidth)
%
par.c1=1;                % Type of the transform(0: complex-valued curvelets,1: real-valued curvelets)
par.c2=1;                % Chooses one of two possibilities for the coefficients at the finest level(1: curvelets,2: wavelets)
par.c3=0.9;              % Thresholding parameter (alpha)
par.niter1=10;           % Number of iteration
% 
rec = zeros(3, 1);    % 3-D vector denoting smooth radius 
par.rec(1) = 5;
par.rec(2) = 5;
par.rec(3) = 1;
par.eps1=0;               % regularization parameter, default 0.0
par.niter2=20;            % number of CG iterations
par.verb=1;               % verbosity flag (default: 0) 

d_amf1=amf(dinl,par);
amfsnr= yc_snr(dcl,d_amf1)
%% Noise attenuation  using drr method 

flow=0;
fhigh=250;
dt=0.004; 
N=4;% rank
K=2;% damping factor
verb=0;

tic
d_drr1=amf_fxydrr(dinl,flow,fhigh,dt,N,K,verb);    
toc 

figure;subplot(3,3,1);imagesc(dcl);title('(a) Clean data');colormap(seis);
subplot(3,3,2);imagesc(dinl);title('(b) data with noise');colormap(seis);
subplot(3,3,3);imagesc(d_bp1);title('(c) Bandpass filter');colormap(seis);
%subplot(2,3,4);imagesc(dn2+dn1);title('(d) data with random and erratic noise');colormap(seis);
subplot(3,3,4);imagesc(d_sosvmf1);title('(e) sosvmf');colormap(seis);
subplot(3,3,5);imagesc(d_fk1);title('(f) fk');colormap(seis);
subplot(3,3,6);imagesc(d_ct1);title('(g) curvelet');colormap(seis);
subplot(3,3,7);imagesc(d_drr1);title('(h) DRR');colormap(seis);
subplot(3,3,8);imagesc(d_amf1);title('(i) AMF');colormap(seis);



is_real=1;           % Type of the transform(0: complex-valued curvelets,1: real-valued curvelets)
finest=2;            % Chooses one of two possibilities for the coefficients at the finest level(1: curvelets,2: wavelets)
alpha=1.2;
niter=10;
ne=20;%number of events;
dt = 4./1000;
tmax = dt*500;
h = [-640:10:630];
tau=linspace(0.1,1.8,ne);
v0=linspace(1800,3000,ne);%exact
randn('state',201819202122);amp = randn(ne,1);%[1., -1.,1];
f0 = 20;
snr = 2000;%default snr=2
L = 6;
seed=201517;
dh=hevents(dt,f0,tmax,h,tau,v0,amp,snr,L,seed);dh=yc_scale(dh,2);
tau1=[0,0];
p=[0.004,-0.004];
amp1=[1,1];
dc=levents(200);
[n1,n2]=size(dc);
mask=rand(1,n2);
mask(logical(mask<0.9))=0;
mask(logical(mask>=0.9))=1;
err_n=zeros(size(dc));
for i=1:n1
    randn('state',123456+i);
    err_n(i,:)=0.2*randn(1,n2).*mask;
end
randn('state',201920);
ran_n=0.1*randn(n1,n2);
dn1=dc+err_n;
dn2=dc+ran_n;

dl = levents(dt,f0,tmax,h,tau1,p,amp1,snr,L,seed);dl(:,32:end)=0;dl=yc_scale(dl,2);
dl2 = levents(dt,f0,tmax,h,tau1,[0.002,-0.002],amp1,snr,L,seed);dl2=yc_scale(dl2,2);
% dl2=0;
randn('state',202021);
n=0.1*randn(size(dl));
% n=0;
d=dc+dl+dl2+n;
dcoh=dl+dl2;
dmix=dc+ran_n+err_n+dl+dl2;
figure;subplot(3,3,1);imagesc(dc);title('(a) Clean data');colormap(seis);
subplot(3,3,2);imagesc(d_bp1);title('(b) data with random noise');colormap(seis);
subplot(2,4,3);imagesc(dn1);title('(c) data with erratic noise');colormap(seis);
%subplot(2,3,4);imagesc(dn2+dn1);title('(d) data with random and erratic noise');colormap(seis);
subplot(2,4,4);imagesc(dc+dcoh);title('(e) data with coherent noise');colormap(seis);
subplot(2,4,5);imagesc(dmix);title('(f) data with mixed noise');colormap(seis);
%% SOF
dipc=str_dip2d(dcl);
dipn=str_dip2d(dinl,100,50,2,10,1,0.000001,[20,50,1],1);
% dipn=str_dip2d(d0,50,50,5,20,1,0.000001,[20,50,1],1);
r=5;
eps=0.1;
order=1;
% dn is the input noisy data, d1 is the output smoothed data
d1=str_pwsmooth_lop2d(dinl,dipn,r,order,eps);
subplot(3,3,9);imagesc(d1);title('(j) SOF');colormap(seis);
subplot(2,4,6);imagesc(d1);title('(g) denoised data from SOF');colormap(seis);
% subplot(5,2,5),wiggle(d5); title('reconstructed data by dsd with sof method ');
noisysnr= yc_snr(dh,dmix);
sofsnr=yc_snr(dh,d1);

%% FDCT
[n1,n2]=size(dcl);
F=ones(n1,n2);                                  % ones(n)返回n*n的1矩阵，频率域
X=fftshift(ifft2(F))*sqrt(prod(size(F)));       % prod返回size(F)的乘积,X是一个见脉冲，标准差为1
C=fdct_wrapping(X,0,finest);                    % 进行曲波变换用的是复曲波,最外层为小波变换
% Compute norm of curvelets (exact)
E=cell(size(C));
for s=1:length(C)
    E{s}=cell(size(C{s}));
    for w=1:length(C{s})
        A=C{s}{w};
        E{s}{w}=sqrt(sum(sum(A.*conj(A)))/prod(size(A)));    %计算A的模，计算标准差，复数域单点相乘
    end
end

Cdn=fdct_wrapping(d1,is_real,finest);     %进行曲波变换用的是实曲波,最外层为小波变换
Smax=length(Cdn);
Sigma0=alpha*median(median(abs(Cdn{Smax}{1})))/0.58;     %求取噪音标准差，选取最大尺度
Sigma=Sigma0;
% sigma=[Sigma,5*Sigma,2*Sigma, Sigma, 0.6*Sigma,Sigma/5];
% sigma=[Sigma,5*Sigma,2*Sigma, Sigma, 0.6*Sigma,Sigma*0.1];
sigma=[Sigma,linspace(2.5*Sigma,0.5*Sigma,niter)];
Sigma=sigma(1);

Ct=Cdn;
for s=2:length(Cdn)
    thresh=Sigma+Sigma*s;    %最外层设置为4*sigma
    for w=1:length(Cdn{s})
        Ct{s}{w}=Cdn{s}{w}.*(abs(Cdn{s}{w})>thresh*E{s}{w});  %大于阈值的保留
    end
end
d3=real(ifdct_wrapping(Ct,is_real,n1,n2));
subplot(3,3,9);imagesc(d3);title('(j) Fdct');colormap(seis);
fdctsnr=yc_snr(dh,d3)
subplot(2,4,7);imagesc(d3);title('(h) denoised data from FDCT');colormap(seis);
%% Dictionary learning with FDCT as intialized dictionary

l1=15;l2=1;
c1=15;c2=100;
% D=dct2(d3,c1,c2);
D=imresize(d_amf1,[c1,c2]);
 
%% 
param.T=15;      %sparsity level
param.D=D;    %initial D
param.niter=40; %number of K-SVD iterations to perform; default: 10
param.mode=1;   %1: sparsity; 0: error
param.K=c2;     %number of atoms, dictionary size
mode=1; l=[15,1];s=[1,1]; perc=1;
%     d5=yc_ksvd_denoise(Z,mode,l,s,perc,param);
    d2=yc_sgk_denoise(d_amf1,mode,l,s,perc,param);
    subplot(3,3,9);imagesc(d2);title('(j) DL');colormap(seis);
    %d2m=yc_ksvd_denoise(d2,mode,l,s,perc,param);
sgksnr=yc_snr(dcl,d2)
subplot(2,4,8);imagesc(d2);title('(i) denoised data from DSD constrained by SOF');colormap(seis);
figure;imagesc([dh,dmix,d2,dmix-d2]);colormap(seis);



%% SOF
dipc=str_dip2d(dh);
dipn=str_dip2d(d2,100,50,2,10,1,0.000001,[20,50,1],1);
% dipn=str_dip2d(d0,50,50,5,20,1,0.000001,[20,50,1],1);
r=5;
eps=0.1;
order=1;
% dn is the input noisy data, d1 is the output smoothed data
d1r=str_pwsmooth_lop2d(d2,dipn,r,order,eps);
yc_snr(dh,d1r)
subplot(3,3,9);imagesc(d1r);title('(j) denoised data from SOF');colormap(seis);
figure;subplot(3,1,1);imagesc([dh,dmix,d1,dmix-d1]);colormap(seis);
subplot(3,1,2);imagesc([dh,dmix,d3,dmix-d3]);colormap(seis);
subplot(3,1,3);imagesc([dh,dmix,d2,dmix-d2]);colormap(seis);
sofsnr=yc_snr(dh,d1);
rect=[10,5,1];niter=20;eps=0;verb=0;
[simi11]=localsimi(dmix-d1,d1,rect,niter,eps,verb);
[simi22]=localsimi(dmix-d3,d3,rect,niter,eps,verb);
[simi33]=localsimi(dmix-d2,d2,rect,niter,eps,verb);
% [simi44]=localsimi(dn-d4,d4,rect,niter,eps,verb);
% [simi55]=localsimi(dn-d5,d5,rect,niter,eps,verb);

figure,subplot(3,1,1);imagesc(simi11);
subplot(3,1,2);imagesc(simi22);
subplot(3,1,3);imagesc(simi33);
% subplot(2,3,4);imagesc(simi44);
% subplot(2,3,5);imagesc(simi55);
E1=mean(mean(simi11))
E2=mean(mean(simi22))
E3=mean(mean(simi33))
% E4=mean(mean(simi44))
% E5=mean(mean(simi55))