clc;
clear all;
close all;
is_real=1;           % Type of the transform(0: complex-valued curvelets,1: real-valued curvelets)
finest=2;            % Chooses one of two possibilities for the coefficients at the finest level(1: curvelets,2: wavelets)
alpha=1.2;
niter=20;
ne=20;%number of events;
dt = 4./1000;
tmax = dt*219;
f0 = 20;
snr = 2000;%default snr=2
L = 6;
seed=201517;
h = [-640:10:630];

% fid=fopen('alaska_1501_534_4ms.bin','r');
% d=fread(fid,[1501,534],'float');
% d=yc_scale(d,2);
% [n1,n2]=size(d);
% mask=rand(1,n2);
% mask(logical(mask<0.9))=0;
% mask(logical(mask>=0.9))=1;
% err_n=zeros(size(d));
% for i=1:n1
%     randn('state',123456+i);
%     err_n(i,:)=0.2*randn(1,n2).*mask;
% end
% randn('state',201920);
% ran_n=0.1*randn(n1,n2);
% dn1=d+err_n+ran_n;
% dn2=dh+ran_n;
% fid=fopen('real.bin','r');
% ori=fread(fid,[800,220],'float');
% dn=yc_scale(ori,2);
% tau1=[0,0];
ne=20;%number of events;
dt = 4./1000;
tmax = dt*219;
h = [-640:10:630];
tau=linspace(0.1,1.8,ne);
v0=linspace(1800,3000,ne);%exact
randn('state',201819202122);amp = randn(ne,1);%[1., -1.,1];
f0 = 20;
snr = 2000;%default snr=2
L = 6;
seed=201517;
% dh=hevents(dt,f0,tmax,h,tau,v0,amp,snr,L,seed);dh=yc_scale(dh,2);
tau1=[0,0];
 p=[0.004,-0.004];
 amp1=[1,1];
 dc=levents(200);
% [n1,n2]=size(dn);
% mask=rand(1,n2);
% mask(logical(mask<0.9))=0;
% mask(logical(mask>=0.9))=1;
% err_n=zeros(size(dh));
% for i=1:n1
%     randn('state',123456+i);
%     err_n(i,:)=0.2*randn(1,n2).*mask;
% end
% randn('state',201920);
% ran_n=0.1*randn(n1,n2);
dn1=dh+err_n;
dn2=dh+ran_n;
dl = levents(dt,f0,tmax,h,tau1,p,amp1,snr,L,seed);dl=yc_scale(dl,2);

dl = levents(dt,f0,tmax,h,tau1,p,amp1,snr,L,seed);dl(:,32:end)=0;dl=yc_scale(dl,2);
dl2 = levents(dt,f0,tmax,h,tau1,[0.002,-0.002],amp1,snr,L,seed);dl2=yc_scale(dl2,2);
dlr = imresize(dl, [800 220]);
dl2r=imresize(dl2, [800 220]);
fid=fopen('real.bin','r');
 ori=fread(fid,[800,220],'float');
% ori=fread(fid,[220,128],'float');
dn=yc_scale(ori,2);
[n1,n2]=size(dn);
figure;imagesc([dn]);colormap(seis);caxis([-0.5,0.5]);

figure;subplot(331);imagesc([dn]);colormap(seis);caxis([-0.5,0.5]);
subplot(332);imagesc([dn+dl2r]);colormap(seis);caxis([-0.5,0.5]);
%%  FX_EMD

d4 = fxemd(dn1,1,120,0.008,1,0);
subplot(3,3,2);imagesc(d4);title('(a) FX-EMD ');colormap(seis);caxis([-0.5,0.5]);


%% FK
d5= yc_fkt(dn1,'ps',40);
subplot(3,3,3);imagesc(d5);title('(b) FK ');colormap(seis);caxis([-0.5,0.5]);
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
X=yc_patch(dn,1,l1,l2,l1/2,l2/2);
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

l1=8;l2=8;
c1=8;c2=16;
X=yc_patch(dn,1,l1,l2,l1/2,l2/2);
param.T = 3;%sparsity level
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
%[Dksvd,Gksvd] = yc_sgk(X,param);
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

[n1,n2]=size(dn);
d2=yc_patch_inv(X2,1,n1,n2,l1,l2,l1/2,l2/2);
subplot(3,3,6);imagesc(d2);title(' DL with  KSVD ');colormap(seis);caxis([-0.5,0.5]);
% subplot(3,4,8);imagesc(d2);title('(h) DL with  KSVD');colormap(seis);
%figure;imagesc([dmix,d2,dmix-d2]);colormap(seis);
%% DMSSA

% flow=0;fhigh=250;dt=0.004;N=2;verb=1;K=2

flow=0;fhigh=150;dt=0.004;N=15;verb=1;K=3
dmssa=fxydmssa(dn(:,:),flow,fhigh,dt,N,K,verb);
dmssasnr=yc_snr(dn1,dmssa)
subplot(3,3,3);imagesc(dmssa);title('(c) DMSSA ');colormap(seis);caxis([-0.5,0.5]);

%% SOSVMF
dipc=str_dip2d(dn);
dipn=str_dip2d(dn,5,20,2,0.01,1,0.000001,[20,5,1],1);
% figure;imagesc([dipc,dipn]);colorbar;colormap(jet);caxis([-1,2]);
% 
% figure('units','normalized','Position',[0.0 0.0 0.6, 1.0],'color','w');
% imagesc(x,t,dipc);
% c = colorbar;c.Label.String = 'Local slope';c.Label.FontSize = 30;%c.Label.FontWeight = bold;
% colormap(jet);caxis([-1,2]);
% ylabel('Time (s)','Fontsize',30);
% xlabel('Trace','Fontsize',30);
% set(gca,'Linewidth',2,'Fontsize',30);
% print(gcf,'-depsc','-r200','l_dip_dh.eps');
% figure('units','normalized','Position',[0.0 0.0 0.6, 1.0],'color','w');
% imagesc(x,t,dipn);
% c = colorbar;c.Label.String = 'Local slope';c.Label.FontSize = 30;%c.Label.FontWeight = bold;
% colormap(jet);caxis([-1,2]);
% ylabel('Time (s)','Fontsize',30);
% xlabel('Trace','Fontsize',30);
% set(gca,'Linewidth',2,'Fontsize',30);
% print(gcf,'-depsc','-r200','l_dip_dn.eps');
type_mf=1;ifsmooth=0;
ns=3;
[~,d8]=pwsmooth_lop_mf(0,0,dipn,[],n1,n2,ns,2,0.01,n1*n2,n1*n2,type_mf,ifsmooth,dn,[]);
d8=reshape(d8,n1,n2);
subplot(3,3,4);imagesc(d8);title('(d) SOSVMF ');colormap(seis);

%% SOF
dipc=str_dip2d(dn);
dipn=str_dip2d(dn,100,50,2,10,1,0.000001,[20,50,1],1);
% dipn=str_dip2d(d0,50,50,5,20,1,0.000001,[20,50,1],1);
r=5;
eps=0.1;
order=2;
% dn is the input noisy data, d1 is the output smoothed data
d3=str_pwsmooth_lop2d(dn,dipn,r,order,eps);
subplot(3,3,5);imagesc(d3);title(' SOF ');colormap(seis);
% subplot(5,2,5),wiggle(d5); title('reconstructed data by dsd with sof method ');
noisysnr= yc_snr(dh,dmix);
sofsnr=yc_snr(dh,d3)


%% FDCT
niter=20;
[n1,n2]=size(d3);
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
%d6=real(ifdct_wrapping(Ct,is_real,n1,n2));
d9=real(ifdct_wrapping(Ct,is_real,n1,n2));
%  figure;subplot(3,3,1);imagesc([dn]);colormap(seis);caxis([-0.5,0.5]);
subplot(3,3,7);imagesc(d9);title(' SOF+FDCT ');colormap(seis);caxis([-0.5,0.5]);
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
par.order1=3;                     % order: accuracy order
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
par.c3=0.4;              % Thresholding parameter (alpha)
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
dout=amf(dn,par);
d_amf=dout;
toc
subplot(3,3,6);imagesc(d_amf);title(' AMF ');colormap(seis);caxis([-0.5,0.5]);
amfsnr=yc_snr(dh,d_amf)

%% 

% l1=25;l2=1;
% c1=25;c2=100;
% D=dct2(d3,c1,c2);
l1=25;l2=25;
c1=25;c2=100;
 D=imresize(d9,[c1,c2]);

%% 
param.T=3;      %sparsity level
param.D=D;    %initial D
param.niter=10; %number of K-SVD iterations to perform; default: 10
param.mode=1;   %1: sparsity; 0: error
param.K=c2;     %number of atoms, dictionary size
mode=1; l=[25,1];s=[1,1]; perc=1;
%     d5=yc_ksvd_denoise(Z,mode,l,s,perc,param);
    d7=yc_sgk_denoise(d9,mode,l,s,perc,param);
    %d2m=yc_ksvd_denoise(d2,mode,l,s,perc,param);
% sgksnr=yc_snr(dh,d7)
%  [pp]=str_dip2d(d7,2,10,2,0.01, 1, 0.000001,[50,50,1],1);%figure;das_imagesc(pp);colormap(jet);
%     ns=8;order=2;eps=0.01;
% d10=pwsmooth_lop_mf(d7,pp,ns,order,eps,0);%SOMF
subplot(3,3,8);imagesc(d7);title(' SOF+DSD ');colormap(seis);caxis([-0.5,0.5]);

%% AMF method
par.dt=0.0005; % sampling
par.flo=0;     % Low frequency in band, default is 0
par.fhi=1000;   % High frequency in band, default is Nyquist
par.nplo=8;    % number of poles for low cutoff
par.nphi=7;    % number of poles for high cutoff
par.phase=0;   % y: minimum phase, n: zero phase
par.verb0=0;   % verbosity flag
%
par.niter=15;                      % number of nonlinear iterations
par.liter=5;                     % liter: number of linear iterations (in divn)
par.order1=7;                     % order: accuracy order
par.eps_dv=0.01;                  % eps_dv: eps for divn  (default: 0.01)
par.eps_cg=1;                     % eps_cg: eps for CG    (default: 1)
par.tol_cg=0.000001;              % tol_cg: tolerence for CG (default: 0.000001)
par.rect(1)=19;                   % rect:  smoothing radius (ndim*1)
par.rect(2)=1;                    % "      "        "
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
par.c1=0;                % Type of the transform(0: complex-valued curvelets,1: real-valued curvelets)
par.c2=1;                % Chooses one of two possibilities for the coefficients at the finest level(1: curvelets,2: wavelets)
par.c3=0.4;              % Thresholding parameter (alpha)
par.niter1=20;           % Number of iteration

% 
rec = zeros(3, 1);    % 3-D vector denoting smooth radius 
par.rec(1) = 1;
par.rec(2) = 1;
par.rec(3) = 1;
par.eps1=15;               % regularization parameter, default 0.0
par.niter2=20;            % number of CG iterations
par.verb=1;               % verbosity flag (default: 0) 


dout=amf(d7,par);
proposed=dout;
% proposedsnr=yc_snr(dh,proposed)
%% 
param.T=5;      %sparsity level
param.D=D;    %initial D
param.niter=30; %number of K-SVD iterations to perform; default: 10
param.mode=1;   %1: sparsity; 0: error
param.K=c2;     %number of atoms, dictionary size
mode=1; l=[15,1];s=[1,1]; perc=1;

    d11=yc_sgk_denoise(proposed,mode,l,s,perc,param);
figure;imagesc(d12);colormap(seis);
% figure;imagesc(d_amf);title(' AMF ');colormap(seis);
% figure;imagesc([dmix,d7,d_amf]);caxis([-0.1,0.1]);colormap("gray");
figure;subplot(331);imagesc(dn1);colormap(seis);title('(a) noisy data ');
subplot(332);imagesc(dmssa);colormap(seis);title('(b) DMSSA ');
subplot(333);imagesc(d8);colormap(seis);title('(c) sosvmf');
subplot(334);imagesc(d2);colormap(seis);title('(d) ksvd ');
subplot(335);imagesc(d3);colormap(seis);title('(e) sof ');
subplot(336);imagesc(d6);colormap(seis);title('(f) FDCT ');
subplot(337);imagesc(d7);colormap(seis);title('(g) sof with dsd');
subplot(338);imagesc(proposed);colormap(seis);title('(proposed');caxis([-0.5,0.5]);

figure;subplot(331);imagesc(dn1);colormap(seis);title('(a)');caxis([-0.5,0.5]);
subplot(332);imagesc(dmssa);colormap(seis);title('(b)');caxis([-0.5,0.5]);
subplot(333);imagesc(d8);colormap(seis);title('(c)');caxis([-0.5,0.5]);
subplot(334);imagesc(d2);colormap(seis);title('(d)');caxis([-0.5,0.5]);
subplot(335);imagesc(d3);colormap(seis);title('(e)');caxis([-0.5,0.5]);
subplot(336);imagesc(d6);colormap(seis);title('(f)');caxis([-0.5,0.5]);
subplot(337);imagesc(d7);colormap(seis);title('(g)');caxis([-0.5,0.5]);
subplot(338);imagesc(d11);colormap(seis);title('(h)');caxis([-0.5,0.5]);
subplot(339);imagesc(d11);colormap(seis);title('(i)');caxis([-0.5,0.5]);
figure;subplot(331);wiggle(dn1);title('(a)');
subplot(332);wiggle(dmssa);title('(b)');
subplot(333);wiggle(d8);title('(c)');
subplot(334);wiggle(d2);title('(d)');
subplot(335);wiggle(d3);title('(e)');
subplot(336);wiggle(d6);title('(f)');
subplot(337);wiggle(d7);title('(g)');
subplot(338);wiggle(proposed);title('(h)');

figure; subplot(1,2,1);wiggle(d7);
subplot(1,2,2);wiggle(proposed);
figure;subplot(331);imagesc(dn1);colormap(seis);title('(a) noisy data ');
subplot(332);imagesc(dmssa);colormap(seis);title('(b) DMSSA ');
subplot(333);imagesc(d8);colormap(seis);title('(c) sosvmf');
subplot(334);imagesc(d2);colormap(seis);title('(d) ksvd ');
subplot(335);imagesc(d3);colormap(seis);title('(e) sof ');
subplot(336);imagesc(d6);colormap(seis);title('(f) FDCT ');
subplot(337);imagesc(d7);colormap(seis);title('(g) sof with dsd');
subplot(338);imagesc(proposed);colormap(seis);title('(proposed');





figure;subplot(2,4,1);imagesc(dmix-dmssa);colormap(seis);title('(a) DMSSA ');
subplot(2,4,2);imagesc(dmix-d8);colormap(seis);title('(b) SOSVMF  ');
subplot(2,4,3);imagesc(dmix-d2);colormap(seis);title('(C) KSVD ');
subplot(2,4,4);imagesc(dmix-d3);colormap(seis);title('(D) SOF ');
subplot(2,4,5);imagesc(dmix-d6);colormap(seis);title('(e) FDCT ');
subplot(2,4,6);imagesc(dmix-d7);colormap(seis);title('(f)  SOF with dsd');
subplot(2,4,7);imagesc(dmix-proposed);colormap(seis);title('(g) proposed ');
sofsnr=yc_snr(dh,d1);
rect=[10,5,1];niter=20;eps=0;verb=0;
[simi11]=localsimi(dmix-dmssa,dmssa,rect,niter,eps,verb);
[simi22]=localsimi(dmix-d8,d8,rect,niter,eps,verb);
[simi33]=localsimi(dmix-d2,d2,rect,niter,eps,verb);
[simi44]=localsimi(dmix-d3,d3,rect,niter,eps,verb);
[simi55]=localsimi(dmix-d6,d6,rect,niter,eps,verb);
[simi66]=localsimi(dmix-d7,d7,rect,niter,eps,verb);
% [simi44]=localsimi(dn-d4,d4,rect,niter,eps,verb);
% [simi55]=localsimi(dn-d5,d5,rect,niter,eps,verb);

figure,subplot(3,2,1);imagesc(simi11);
subplot(3,2,2);imagesc(simi22);
subplot(3,2,3);imagesc(simi33);
subplot(3,2,4);imagesc(simi44);
subplot(3,2,5);imagesc(simi55);
subplot(3,2,6);imagesc(simi66);



% subplot(2,3,4);imagesc(simi44);
% subplot(2,3,5);imagesc(simi55);
E1=mean(mean(simi11))
E2=mean(mean(simi22))
E3=mean(mean(simi33))
E4=mean(mean(simi44))
E5=mean(mean(simi55))
E6=mean(mean(simi66))
% E4=mean(mean(simi44))
% E5=mean(mean(simi55))
% figure;imagesc([d1]);colormap(seis);caxis([-0.5,0.5]);

% figure; subplot(3,3,1);imagesc([dn]);colormap(seis);caxis([-0.5,0.5]);
figure; subplot(3,3,1);imagesc([d0]);colormap(seis);caxis([-0.5,0.5]);
%%  FX_EMD

d4 = fxemd(dn,1,120,0.008,1,0);
subplot(3,3,2);imagesc(d4);title('(a) FX-EMD ');colormap(seis);caxis([-0.5,0.5]);


%% FK
d5= yc_fkt(dn,'ps',40);
subplot(3,3,3);imagesc(d5);title('(b) FK ');colormap(seis);caxis([-0.5,0.5]);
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
X=yc_patch(dn,1,l1,l2,l1/2,l2/2);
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

l1=8;l2=8;
c1=8;c2=16;
X=yc_patch(dn,1,l1,l2,l1/2,l2/2);
param.T = 3;%sparsity level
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

[n1,n2]=size(dn);
d2=yc_patch_inv(X2,1,n1,n2,l1,l2,l1/2,l2/2);
subplot(3,3,4);imagesc(d2);title('(c) DL with  KSVD ');colormap(seis);caxis([-0.5,0.5]);
% subplot(3,4,8);imagesc(d2);title('(h) DL with  KSVD');colormap(seis);
%figure;imagesc([dmix,d2,dmix-d2]);colormap(seis);
%% DMSSA

flow=0;fhigh=250;dt=0.004;N=2;verb=1;K=2
dmssa=fxydmssa(dn(:,:),flow,fhigh,dt,N,K,verb);
subplot(3,3,5);imagesc(dmssa);title('(d) DMSSA ');colormap(seis);caxis([-0.5,0.5]);

%% SOSVMF
dipc=str_dip2d(dh);
dipn=str_dip2d(dmix,5,20,2,0.01,1,0.000001,[20,5,1],1);
% figure;imagesc([dipc,dipn]);colorbar;colormap(jet);caxis([-1,2]);
% 
% figure('units','normalized','Position',[0.0 0.0 0.6, 1.0],'color','w');
% imagesc(x,t,dipc);
% c = colorbar;c.Label.String = 'Local slope';c.Label.FontSize = 30;%c.Label.FontWeight = bold;
% colormap(jet);caxis([-1,2]);
% ylabel('Time (s)','Fontsize',30);
% xlabel('Trace','Fontsize',30);
% set(gca,'Linewidth',2,'Fontsize',30);
% print(gcf,'-depsc','-r200','l_dip_dh.eps');
% figure('units','normalized','Position',[0.0 0.0 0.6, 1.0],'color','w');
% imagesc(x,t,dipn);
% c = colorbar;c.Label.String = 'Local slope';c.Label.FontSize = 30;%c.Label.FontWeight = bold;
% colormap(jet);caxis([-1,2]);
% ylabel('Time (s)','Fontsize',30);
% xlabel('Trace','Fontsize',30);
% set(gca,'Linewidth',2,'Fontsize',30);
% print(gcf,'-depsc','-r200','l_dip_dn.eps');
type_mf=1;ifsmooth=0;
ns=3;
[~,d8]=pwsmooth_lop_mf(0,0,dipn,[],n1,n2,ns,2,0.01,n1*n2,n1*n2,type_mf,ifsmooth,dmix,[]);
d8=reshape(d8,n1,n2);
subplot(3,3,5);imagesc(d8);title('(e) SOSVMF ');colormap(seis);

%% SOF
dipc=str_dip2d(dh);
dipn=str_dip2d(dmix,100,50,2,10,1,0.000001,[20,50,1],1);
% dipn=str_dip2d(d0,50,50,5,20,1,0.000001,[20,50,1],1);
r=5;
eps=0.1;
order=2;
% dn is the input noisy data, d1 is the output smoothed data
d3=str_pwsmooth_lop2d(dmix,dipn,r,order,eps);
%subplot(3,3,6);imagesc(d3);title(' SOF ');colormap(seis);
% subplot(5,2,5),wiggle(d5); title('reconstructed data by dsd with sof method ');
noisysnr= yc_snr(dh,dmix);
sofsnr=yc_snr(dh,d3)


%% FDCT
niter=20;
[n1,n2]=size(dn);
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

Cdn=fdct_wrapping(dn,is_real,finest);     %进行曲波变换用的是实曲波,最外层为小波变换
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
 figure;subplot(3,3,1);imagesc([dn]);colormap(seis);caxis([-0.5,0.5]);
subplot(3,3,5);imagesc(d6);title(' FDCT ');colormap(seis);caxis([-0.5,0.5]);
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
par.order1=3;                     % order: accuracy order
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
par.c3=0.4;              % Thresholding parameter (alpha)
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
dout=amf(dn,par);
d_amf=dout;
toc
subplot(3,3,6);imagesc(d_amf);title(' AMF ');colormap(seis);caxis([-0.5,0.5]);
amfsnr=yc_snr(dh,d_amf)

%% 

% l1=25;l2=1;
% c1=25;c2=100;
% D=dct2(d3,c1,c2);
l1=25;l2=25;
c1=25;c2=100;
 D=imresize(d6,[c1,c2]);

%% 
param.T=3;      %sparsity level
param.D=D;    %initial D
param.niter=10; %number of K-SVD iterations to perform; default: 10
param.mode=1;   %1: sparsity; 0: error
param.K=c2;     %number of atoms, dictionary size
mode=1; l=[25,1];s=[1,1]; perc=1;
%     d5=yc_ksvd_denoise(Z,mode,l,s,perc,param);
    d7=yc_sgk_denoise(d6,mode,l,s,perc,param);
    %d2m=yc_ksvd_denoise(d2,mode,l,s,perc,param);
% sgksnr=yc_snr(dh,d7)
%  [pp]=str_dip2d(d7,2,10,2,0.01, 1, 0.000001,[50,50,1],1);%figure;das_imagesc(pp);colormap(jet);
%     ns=8;order=2;eps=0.01;
% d10=pwsmooth_lop_mf(d7,pp,ns,order,eps,0);%SOMF
subplot(3,3,6);imagesc(d7);title(' DSD ');colormap(seis);caxis([-0.5,0.5]);

%% AMF method
par.dt=0.0005; % sampling
par.flo=0;     % Low frequency in band, default is 0
par.fhi=1000;   % High frequency in band, default is Nyquist
par.nplo=8;    % number of poles for low cutoff
par.nphi=7;    % number of poles for high cutoff
par.phase=0;   % y: minimum phase, n: zero phase
par.verb0=0;   % verbosity flag
%
par.niter=15;                      % number of nonlinear iterations
par.liter=5;                     % liter: number of linear iterations (in divn)
par.order1=5;                     % order: accuracy order
par.eps_dv=0.01;                  % eps_dv: eps for divn  (default: 0.01)
par.eps_cg=1;                     % eps_cg: eps for CG    (default: 1)
par.tol_cg=0.000001;              % tol_cg: tolerence for CG (default: 0.000001)
par.rect(1)=19;                   % rect:  smoothing radius (ndim*1)
par.rect(2)=1;                    % "      "        "
par.rect(3)=1;                    % "      "        "
par.verb1=1;                      % verbosity flag

par.adj=0;                        % adjoint flag
par.add=0;                        % adding flag
par.ns=9;                         % spray radius
par.order2=1;                     % PWD order
par.eps=0.01;                     % regularization (default:0.01);
par.ndn=n1*n2;                    % size of dn (n1*n2)
par.nds=n1*n2;                    % size of ds (n1*n2)
par.type_mf=1;                    % 0 (MF) or 1 (SVMF)
par.ifsmooth=0;                   % 1 (if smooth) or 0 (only MF)
% 
par.w=0.0;               % half width (in percentage) of the cone filter (i.e., w*nk=nwidth)
%
par.c1=0;                % Type of the transform(0: complex-valued curvelets,1: real-valued curvelets)
par.c2=1;                % Chooses one of two possibilities for the coefficients at the finest level(1: curvelets,2: wavelets)
par.c3=0.4;              % Thresholding parameter (alpha)
par.niter1=20;           % Number of iteration

% 
rec = zeros(3, 1);    % 3-D vector denoting smooth radius 
par.rec(1) = 1;
par.rec(2) = 1;
par.rec(3) = 1;
par.eps1=15;               % regularization parameter, default 0.0
par.niter2=20;            % number of CG iterations
par.verb=1;               % verbosity flag (default: 0) 


dout=amf(d7,par);
proposed=dout;
proposedsnr=yc_snr(dh,proposed)
subplot(3,3,7);imagesc(proposed);title(' Proposed ');colormap(seis);
figure;imagesc(d_amf);title(' AMF ');colormap(seis);
figure;imagesc([dmix,d7,d_amf]);caxis([-0.1,0.1]);colormap("gray");
figure;subplot(331);imagesc(dmix);colormap(seis);title('(a) noisy data ');
subplot(332);imagesc(dmssa);colormap(seis);title('(b) DMSSA ');
subplot(333);imagesc(d8);colormap(seis);title('(c) sosvmf');
subplot(334);imagesc(d2);colormap(seis);title('(d) ksvd ');
subplot(335);imagesc(d3);colormap(seis);title('(e) sof ');
subplot(336);imagesc(d6);colormap(seis);title('(f) FDCT ');
subplot(337);imagesc(d7);colormap(seis);title('(g) sof with dsd');
subplot(338);imagesc(proposed);colormap(seis);title('(proposed');caxis([-0.5,0.5]);







figure;subplot(2,4,1);imagesc(dmix-dmssa);colormap(seis);title('(a) DMSSA ');
subplot(2,4,2);imagesc(dmix-d8);colormap(seis);title('(b) SOSVMF  ');
subplot(2,4,3);imagesc(dmix-d2);colormap(seis);title('(C) KSVD ');
subplot(2,4,4);imagesc(dmix-d3);colormap(seis);title('(D) SOF ');
subplot(2,4,5);imagesc(dmix-d6);colormap(seis);title('(e) FDCT ');
subplot(2,4,6);imagesc(dmix-d7);colormap(seis);title('(f)  SOF with dsd');
subplot(2,4,7);imagesc(dmix-proposed);colormap(seis);title('(g) proposed ');
sofsnr=yc_snr(dh,d1);
rect=[10,5,1];niter=20;eps=0;verb=0;
[simi11]=localsimi(dmix-dmssa,dmssa,rect,niter,eps,verb);
[simi22]=localsimi(dmix-d8,d8,rect,niter,eps,verb);
[simi33]=localsimi(dmix-d2,d2,rect,niter,eps,verb);
[simi44]=localsimi(dmix-d3,d3,rect,niter,eps,verb);
[simi55]=localsimi(dmix-d6,d6,rect,niter,eps,verb);
[simi66]=localsimi(dmix-d7,d7,rect,niter,eps,verb);
% [simi44]=localsimi(dn-d4,d4,rect,niter,eps,verb);
% [simi55]=localsimi(dn-d5,d5,rect,niter,eps,verb);

figure,subplot(3,2,1);imagesc(simi11);
subplot(3,2,2);imagesc(simi22);
subplot(3,2,3);imagesc(simi33);
subplot(3,2,4);imagesc(simi44);
subplot(3,2,5);imagesc(simi55);
subplot(3,2,6);imagesc(simi66);



% subplot(2,3,4);imagesc(simi44);
% subplot(2,3,5);imagesc(simi55);
E1=mean(mean(simi11))
E2=mean(mean(simi22))
E3=mean(mean(simi33))
E4=mean(mean(simi44))
E5=mean(mean(simi55))
E6=mean(mean(simi66))
% E4=mean(mean(simi44))
% E5=mean(mean(simi55))