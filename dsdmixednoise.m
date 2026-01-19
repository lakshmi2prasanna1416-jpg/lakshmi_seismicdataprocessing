clc;
clear all;
close all;
is_real=1;           % Type of the transform(0: complex-valued curvelets,1: real-valued curvelets)
finest=2;            % Chooses one of two possibilities for the coefficients at the finest level(1: curvelets,2: wavelets)
alpha=1.2;
niter=20;
ne=20;%number of events;
dt = 4./1000;
tmax = dt*127;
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
[n1,n2]=size(dh);
mask=rand(1,n2);
mask(logical(mask<0.9))=0;
mask(logical(mask>=0.9))=1;
err_n=zeros(size(dh));
for i=1:n1
    randn('state',123456+i);
    err_n(i,:)=0.2*randn(1,n2).*mask;
end
randn('state',201920);
ran_n=0.1*randn(n1,n2);
dn1=dh+err_n;
dn2=dh+ran_n;

dl = levents(dt,f0,tmax,h,tau1,p,amp1,snr,L,seed);dl(:,32:end)=0;dl=yc_scale(dl,2);
dl2 = levents(dt,f0,tmax,h,tau1,[0.002,-0.002],amp1,snr,L,seed);dl2=yc_scale(dl2,2);
% dl2=0;
randn('state',202021);
n=0.1*randn(size(dl));
% n=0;
d=dh+dl+dl2+n;
dcoh=dl+dl2;
dmix=dh+ran_n+err_n+dl+dl2;
figure;subplot(2,3,1);imagesc(dh);title('(a) Clean data');colormap(seis);
subplot(2,3,2);imagesc(dn2);title('(b) data with random noise');colormap(seis);
subplot(2,3,3);imagesc(dn1);title('(c) data with erratic noise');colormap(seis);
%subplot(2,3,4);imagesc(dn2+dn1);title('(d) data with random and erratic noise');colormap(seis);
subplot(2,3,4);imagesc(dh+dcoh);title('(d) data with coherent noise');colormap(seis);
subplot(2,3,5);imagesc(dmix);title('(e) data with mixed noise');colormap(seis);
figure;subplot(2,3,1);imagesc(dh);title('(a)');colormap(seis);
subplot(2,3,2);imagesc(dn2);title('(b)');colormap(seis);
subplot(2,3,3);imagesc(dn1);title('(c)');colormap(seis);
%subplot(2,3,4);imagesc(dn2+dn1);title('(d) data with random and erratic noise');colormap(seis);
subplot(2,3,4);imagesc(dh+dcoh);title('(d)');colormap(seis);
subplot(2,3,5);imagesc(dmix);title('(e)');colormap(seis);

%%  FX_EMD

d4 = fxemd(dmix,1,100,0.004,1,0);
figure; subplot(3,3,1);imagesc(d4);title('(a) FX-EMD ');colormap(seis);


%% FK
d5= yc_fkt(dmix,'ps',40);
subplot(3,3,2);imagesc(d5);title('(b) FK ');colormap(seis);
% figure;imagesc([d,d5,d-d5]);caxis([-0.10,0.10]);colormap(gray);
%%  Dictionary learning method ( KSVD)

l1=8;l2=8;
c1=8;c2=16;%size of the 1D cosine dictionary (if c2>c1, overcomplete)
%% DCT dictionary (dctmtx will generates orthogonal transform)
dct=zeros(c1,c2);
for k=0:1:c2-1
    V=cos([0:1:c1-1]'*k*pi/c2);
    if k>0
        V=V-mean(V);
    end
    dct(:,k+1)=V/norm(V);
end
DCT=kron(dct,dct);%2D DCT dictionary (64,256)
% 
%% plot the first 64 atoms
figure;
for ia=1:64
        subplot(8,8,ia);imagesc(reshape(DCT(:,ia),c1,c1));
end

%% testing patch/patch_inv function
% decompose the image into patches:
X=yc_patch(dmix,1,l1,l2,l1/2,l2/2);
% OMP for G
nd=size(X,2);               %in this case = 3969
G=zeros(c2*c2,1);%d1=d2_o1;
K=3;
tic
for i2=1:nd
    G(:,i2)=yc_omp0(DCT,X(:,i2),K);
    if mod(i2,50)==0
        fprintf('i2=%d/%d is finished\n',i2,nd);
    end
end
toc
X1=DCT*G;
% 
% insert patches into the image
[n1,n2]=size(dh);
d1=yc_patch_inv(X1,1,n1,n2,l1,l2,l1/2,l2/2);
%figure;imagesc([dmix,d1,dmix-d1]);colormap(seis);

% 
% 
%% K-SVD
%NOTE that the initial code uses the standard KSVD toolbox
%However, this demo script uses the standalone yc_ksvd.m function.
tic
l1=8;l2=8;
c1=8;c2=32;%size of the 1D cosine dictionary (if c2>c1, overcomplete)
%% DCT dictionary (dctmtx will generates orthogonal transform)
D=imresize(dh,[c1,c2]);
param.T = 5;%sparsity level
param.D=DCT;
param.niter=30;
param.K=64;     %number of atoms, dictionary size
natom=param.K;
param.mode=1;   %1: sparsity; 0: error

seed=201819;%fine
seed=2018192021;%some energy
seed=0123456789;
rng(seed,'twister');
randn('state',seed);
rand('state',seed);
%[Dksvd,Gksvd,err] = ksvd(params,'');
[Dksvd,Gksvd] = yc_ksvd(X,param);
norm(Dksvd)

% Gksvd0=Gksvd;
% Gksvd=yc_pthresh(Gksvd0,'ph',1);
X2=Dksvd*Gksvd;

% for i2=1:nd
%     Gksvd_omp(:,i2)=yc_omp0(Dksvd,X(:,i2),K);
%     if mod(i2,50)==0
%         fprintf('i2=%d/%d is finished\n',i2,nd);
%     end
% end
% X2_omp=Dksvd*Gksvd_omp;
% d2_omp=yc_patch_inv(X2_omp,1,n1,n2,l1,l2,l1/2,l2/2);
% figure;imagesc([d,d2_omp,d-d2_omp]);colormap(seis);

[n1,n2]=size(dmix);
d2=yc_patch_inv(X2,1,n1,n2,l1,l2,l1/2,l2/2);
toc
subplot(3,3,3);imagesc(d2);title('(c) DL with  KSVD ');colormap(seis);
ksvdsnr=yc_snr(dh,d2)
ksvdmse=immse(dh,d2)
% subplot(3,4,8);imagesc(d2);title('(h) DL with  KSVD');colormap(seis);
%figure;imagesc([dmix,d2,dmix-d2]);colormap(seis);
%% DMSSA
tic
flow=0;fhigh=150;dt=0.004;N=15;verb=1;K=3
dmssa=fxydmssa(dmix(:,:),flow,fhigh,dt,N,K,verb);
toc
dmssasnr=yc_snr(dh,dmssa)
dmmsamse=immse(dh,dmssa)
subplot(3,3,4);imagesc(dmssa);title('(d) DMSSA ');colormap(seis);

%% SOSVMF
tic
dipc=str_dip2d(dh);
dipn=str_dip2d(dmix,5,20,2,0.01,1,0.000001,[20,5,1],1);
type_mf=1;ifsmooth=0;
ns=3;
[~,d8]=pwsmooth_lop_mf(0,0,dipn,[],n1,n2,ns,2,0.01,n1*n2,n1*n2,type_mf,ifsmooth,dmix,[]);
d8=reshape(d8,n1,n2);
toc
subplot(3,3,5);imagesc(d8);title('(e) SOSVMF ');colormap(seis);
sosvmfsnr=yc_snr(dh,d8)
msesosvmf=immse(dh,d8)
%% SOF
dipc=str_dip2d(dh);
dipn=str_dip2d(dmix,100,50,2,10,1,0.000001,[20,50,1],1);
% dipn=str_dip2d(d0,50,50,5,20,1,0.000001,[20,50,1],1);
r=5;
eps=0.1;
order=2;
% dn is the input noisy data, d1 is the output smoothed data
d3=str_pwsmooth_lop2d(dmix,dipn,r,order,eps);
sofsnr=yc_snr(dh,d3)
msesof=immse(dh,d3)
%subplot(3,3,6);imagesc(d3);title(' SOF ');colormap(seis);
% subplot(5,2,5),wiggle(d5); title('reconstructed data by dsd with sof method ');
noisysnr= yc_snr(dh,dmix);
sofsnr=yc_snr(dh,d3)
figure;imagesc(dmix),colormap(seis);
figure;imagesc(d3),colormap(seis);

%% FDCT
niter=20;
[n1,n2]=size(dh);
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

Cdn=fdct_wrapping(d3,is_real,finest);     %进行曲波变换用的是实曲波,最外层为小波变换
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
d6=real(ifdct_wrapping(Ct,is_real,n1,n2));
fdctsnr=yc_snr(dh,d6)
msefdct=immse(dh,d6)
subplot(3,3,7);imagesc(d6);title(' FDCT WITH FILTERED DATA ');colormap(seis);
% subplot(2,4,7);imagesc(d3);title('(h) denoised data from FDCT');colormap(seis);
%% Iterative FDCT



%% %迭代去噪，输入为原始信号以及初始去噪结果
Sigma=Sigma0;
% sigma=[Sigma,5*Sigma,2*Sigma, Sigma, 0.6*Sigma,Sigma/5];
% sigma=[Sigma,5*Sigma,2*Sigma, Sigma, 0.6*Sigma,Sigma*0.1];
sigma=[Sigma,linspace(2.5*Sigma,0.5*Sigma,niter)];
% [-1,yc_snr(dh,dmix)]
% [0,yc_snr(dh,d1c)]
for i=1:niter
    P=(dmix-d6);
    inter=abs(P-median(P(:)));
    delta=median(inter(:))/0.675*1.345
    E_out=siga(P,delta);
    Z=d6+E_out;   %得到该循环中奇异噪音衰减后的结果
    
    Cdn=fdct_wrapping(Z,is_real,finest);     %进行曲波变换用的是实曲波,最外层为小波变换
    
    Smax=length(Cdn);
    Sigma=sigma(i+1);     %求取噪音标准差，选取最大尺度
    
    Ct=Cdn;
    for s=2:length(Cdn)
        thresh=Sigma+Sigma*s;
        for w=1:length(Cdn{s})
            Ct{s}{w}=Cdn{s}{w}.*(abs(Cdn{s}{w})>thresh*E{s}{w});
        end
    end
    d1i=real(ifdct_wrapping(Ct,is_real,n1,n2));
%     [i,yc_snr(dh,d1)]
    
    pause(1);figure(2);imagesc([dmix,d1i,dmix-d1i]);caxis([-0.5,0.5]);
end
iterativecurveletsnr= yc_snr(dh,d1i)
%% %% AMF method
par.dt=0.0005; % sampling
par.flo=0;     % Low frequency in band, default is 0
par.fhi=651;   % High frequency in band, default is Nyquist
par.nplo=7;    % number of poles for low cutoff
par.nphi=6;    % number of poles for high cutoff
par.phase=0;   % y: minimum phase, n: zero phase
par.verb0=0;   % verbosity flag
%
par.niter=4;                      % number of nonlinear iterations
par.liter=20;                     % liter: number of linear iterations (in divn)
par.order1=5;                     % order: accuracy order
par.eps_dv=0.01;                  % eps_dv: eps for divn  (default: 0.01)
par.eps_cg=1;                     % eps_cg: eps for CG    (default: 1)
par.tol_cg=0.000001;              % tol_cg: tolerence for CG (default: 0.000001)
par.rect(1)=11;                   % rect:  smoothing radius (ndim*1)
par.rect(2)=5;                    % "      "        "
par.rect(3)=1;                    % "      "        "
par.verb1=1;                      % verbosity flag

par.adj=0;                        % adjoint flag
par.add=0;                        % adding flag
par.ns=9;                         % spray radius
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
par.c2=2;                % Chooses one of two possibilities for the coefficients at the finest level(1: curvelets,2: wavelets)
par.c3=1;              % Thresholding parameter (alpha)
par.niter1=10;           % Number of iteration

% 
rec = zeros(3, 1);    % 3-D vector denoting smooth radius 
par.rec(1) = 8;
par.rec(2) = 8;
par.rec(3) = 1;
par.eps1=0;               % regularization parameter, default 0.0
par.niter2=20;            % number of CG iterations
par.verb=1;               % verbosity flag (default: 0) 

tic
dout=amf(d7,par);
d_amf=dout;
toc
subplot(3,3,8);imagesc(d_amf);title(' AMF ');colormap(seis);
amfsnr=yc_snr(dh,d_amf)

%% 

l1=15;l2=1;
c1=15;c2=100;
% D=dct2(d3,c1,c2);

%D=imresize(dh,[c1,c2]);
 
%% 
param.T=5;      %sparsity level
param.D=D;    %initial D
param.niter=30; %number of K-SVD iterations to perform; default: 10
param.mode=1;   %1: sparsity; 0: error
param.K=c2;     %number of atoms, dictionary size
mode=1; l=[15,1];s=[1,1]; perc=1;
     d5=yc_ksvd_denoise(dmix,mode,l,s,perc,param);
    d7=yc_sgk_denoise(d6,mode,l,s,perc,param);
    %d2m=yc_ksvd_denoise(d2,mode,l,s,perc,param);
proposedsnr=yc_snr(dh,d7)
SOFDSDMSE=immse(dh,d7)
subplot(3,3,8);imagesc(d7);title(' DSD constrained by SOF ');colormap(seis);
figure;imagesc(d7),colormap(seis);
%% 

%% AMF method applied on double sparse DL output 
par.dt=0.0005; % sampling
par.flo=0;     % Low frequency in band, default is 0
par.fhi=1000;   % High frequency in band, default is Nyquist
par.nplo=20;    % number of poles for low cutoff
par.nphi=9;    % number of poles for high cutoff
par.phase=0;   % y: minimum phase, n: zero phase
par.verb0=0;   % verbosity flag
%
par.niter=35;                      % number of nonlinear iterations
par.liter=20;                     % liter: number of linear iterations (in divn)
par.order1=9;                     % order: accuracy order
par.eps_dv=0.5;                  % eps_dv: eps for divn  (default: 0.01)
par.eps_cg=1;                     % eps_cg: eps for CG    (default: 1)
par.tol_cg=0.000008;              % tol_cg: tolerence for CG (default: 0.000001)
par.rect(1)=25;                   % rect:  smoothing radius (ndim*1)
par.rect(2)=1;                    % "      "        "
par.rect(3)=1;                    % "      "        "
par.verb1=1;                      % verbosity flag

par.adj=0;                        % adjoint flag
par.add=0;                        % adding flag
par.ns=10;                         % spray radius
par.order2=1;                     % PWD order
par.eps=0.1;                     % regularization (default:0.01);
par.ndn=n1*n2;                    % size of dn (n1*n2)
par.nds=n1*n2;                    % size of ds (n1*n2)
par.type_mf=1;                    % 0 (MF) or 1 (SVMF)
par.ifsmooth=0;                   % 1 (if smooth) or 0 (only MF)
% 
par.w=0.0;               % half width (in percentage) of the cone filter (i.e., w*nk=nwidth)
%
par.c1=0;                % Type of the transform(0: complex-valued curvelets,1: real-valued curvelets)
par.c2=1;                % Chooses one of two possibilities for the coefficients at the finest level(1: curvelets,2: wavelets)
par.c3=6.5;              % Thresholding parameter (alpha)
par.niter1=20;           % Number of iteration

% 
rec = zeros(3, 1);    % 3-D vector denoting smooth radius 
par.rec(1) = 2;
par.rec(2) = 1;
par.rec(3) = 1;
par.eps1=50;               % regularization parameter, default 0.0
par.niter2=30;            % number of CG iterations
par.verb=1;               % verbosity flag (default: 0) 
dout=amf(d7,par);
proposed=dout;
proposedsnr1=yc_snr(dh,proposed)
proposedmse=immse(dh,proposed)
subplot(3,3,9);imagesc(proposed);title(' Proposed ');colormap(seis);
figure;imagesc(proposed);colormap(seis);

% Data
Ms = 10; % number of iteration in reconstruction
pds = 4; % value of palnck's constant
sg = 2.5; % Gaussian Variance (smoothing)

%image denoising using QAB
[I_result] = image_denoising_QAB(dh,proposed,Ms,pds,sg);
qabsnr=yc_snr(dh,I_result)
%% 
param.T=5;      %sparsity level
param.D=D;    %initial D
param.niter=30; %number of K-SVD iterations to perform; default: 10
param.mode=1;   %1: sparsity; 0: error
param.K=c2;     %number of atoms, dictionary size
mode=1; l=[15,1];s=[1,1]; perc=1;

    d11=yc_sgk_denoise(proposed,mode,l,s,perc,param);
figure;imagesc(d11);colormap(seis);
triplesparsesnr=yc_snr(dh,d11)


figure;imagesc(d12);colormap(seis);
multiplesparsesnr=yc_snr(dh,d12)
figure;subplot(331);imagesc(dmix);colormap(seis);title('(a) noisy data ');
subplot(332);imagesc(dmssa);colormap(seis);title('(b) DMSSA ');
subplot(333);imagesc(d8);colormap(seis);title('(c) sosvmf');
subplot(334);imagesc(d2);colormap(seis);title('(d) ksvd ');
subplot(335);imagesc(d3);colormap(seis);title('(e) sof ');
subplot(336);imagesc(d6);colormap(seis);title('(f) FDCT ');
subplot(337);imagesc(d7);colormap(seis);title('(g) sof with dsd');
subplot(338);imagesc(proposed);colormap(seis);title('(DSD with multistage filtering ');

subplot(339);imagesc(I_result);colormap(seis);title('(Proposed method');

figure;subplot(331);imagesc(dmix);colormap(seis);title('(a)');
subplot(332);imagesc(dmssa);colormap(seis);title('(b)');
subplot(333);imagesc(d8);colormap(seis);title('(c)');
subplot(334);imagesc(d2);colormap(seis);title('(d)');
subplot(335);imagesc(d3);colormap(seis);title('(e)');
subplot(336);imagesc(d6);colormap(seis);title('(f) ');
subplot(337);imagesc(d7);colormap(seis);title('(g)');
subplot(338);imagesc(proposed);colormap(seis);title('(h)');
subplot(339);imagesc(d11);colormap(seis);title('(i)');


figure;subplot(2,4,1);imagesc(dmix-dmssa);colormap(seis);title('(a) DMSSA ');
subplot(2,4,2);imagesc(dmix-d8);colormap(seis);title('(b) SOSVMF  ');
subplot(2,4,3);imagesc(dmix-d2);colormap(seis);title('(C) KSVD ');
subplot(2,4,4);imagesc(dmix-d3);colormap(seis);title('(D) SOF ');
subplot(2,4,5);imagesc(dmix-d6);colormap(seis);title('(e) SOF+FDCT ');
subplot(2,4,6);imagesc(dmix-d7);colormap(seis);title('(f)  SOF+DSD');
subplot(2,4,7);imagesc(dmix-proposed);colormap(seis);title('(g) SOF+DSD+AMF ');

subplot(2,4,8);imagesc(dmix-I_result);colormap(seis);title('(h) QAB ');
%% Noise sections 

figure;subplot(2,4,1);imagesc(dmix-dmssa);colormap(seis);title('(a)');
subplot(2,4,2);imagesc(dmix-d8);colormap(seis);title('(b');
subplot(2,4,3);imagesc(dmix-d2);colormap(seis);title('(c)');
subplot(2,4,4);imagesc(dmix-d3);colormap(seis);title('(d)');
subplot(2,4,5);imagesc(dmix-d6);colormap(seis);title('(e)');
subplot(2,4,6);imagesc(dmix-d7);colormap(seis);title('(f)');
subplot(2,4,7);imagesc(dmix-proposed);colormap(seis);title('(g)');
subplot(2,4,8);imagesc(dmix-d11);colormap(seis);title('(h)');
subplot(2,4,8);imagesc(dmix-d11);colormap(seis);title('(h) triple sparse ');
sofsnr=yc_snr(dh,d1);
rect=[10,5,1];niter=20;eps=0;verb=0;
[simi11]=localsimi(dmix-dmssa,dmssa,rect,niter,eps,verb);
[simi22]=localsimi(dmix-d8,d8,rect,niter,eps,verb);
[simi33]=localsimi(dmix-d2,d2,rect,niter,eps,verb);
[simi44]=localsimi(dmix-d3,d3,rect,niter,eps,verb);
[simi55]=localsimi(dmix-d6,d6,rect,niter,eps,verb);
[simi66]=localsimi(dmix-d7,d7,rect,niter,eps,verb);
[simi77]=localsimi(dmix-proposed,proposed,rect,niter,eps,verb);
[simi88]=localsimi(dmix-I_result,I_result,rect,niter,eps,verb);
% [simi44]=localsimi(dn-d4,d4,rect,niter,eps,verb);
% [simi55]=localsimi(dn-d5,d5,rect,niter,eps,verb);

figure,subplot(2,4,1);imagesc(simi11);title('(a)');
subplot(2,4,2);imagesc(simi22);title('(b)');
subplot(2,4,3);imagesc(simi33);title('(c)');
subplot(2,4,4);imagesc(simi44);title('(d)');
subplot(2,4,5);imagesc(simi55);title('(e)');
subplot(2,4,6);imagesc(simi66);title('(f)');
subplot(2,4,7);imagesc(simi77);title('(g)');
subplot(2,4,8);imagesc(simi88);


% subplot(2,3,4);imagesc(simi44);
% subplot(2,3,5);imagesc(simi55);
E1=mean(mean(simi11))
E2=mean(mean(simi22))
E3=mean(mean(simi33))
E4=mean(mean(simi44))
E5=mean(mean(simi55))
E6=mean(mean(simi66))
E7=mean(mean(simi77))
E8=mean(mean(simi88))
% E4=mean(mean(simi44))
% E5=mean(mean(simi55))