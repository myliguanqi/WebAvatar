# WebAvatar | Expression Studio (GNM v4 + 4K PBR + MV Gabor 3D Hair)

基于 **Google GNM v4** 参数化头部模型、**4K 多视角 PBR 皮肤（4K 颜色 + 4K 微毛孔法线 + 2K 粗糙度/SSS/空腔 AO，含双耳背面与耳甲腔精准修复）**、**2K 动态闭眼/微笑贴图**、**多视角照片烘焙 3D 头发外壳 + 40,000 根 RK2 Gabor 追踪微发丝**（带实时 4 顶点头皮平滑锚点）与 **备选 `SH-1` 3DGS 头发** 构建的纯前端原生 **WebGL 2** 实时数字人表情工作室。

- **零构建依赖**：纯静态 HTML + ES Modules + WebGL 2 + Web Worker，无需 Webpack / Vite / Three.js
- **极致性能**：原生 Retina `HD 2×` 模式下稳定 **117–144 FPS**（含 4K PBR 全脸与侧脸微毛孔法线、双耳耳廓 SSS 透光、多视角烘焙发壳 + 40k 子像素 AA 各向异性微发丝与实时头皮锚定跟随）
- **紧凑体积**：当前部署的 `Clara` 完整资产包总计约 **28 MB**（`avatar_bundle.bin` **3.2 MB** + 多视角精细头发 `hair_groom.bin` **9.8 MB** + 2K 头发贴图 **2.8 MB** + 4K/2K/1K 皮肤/表情/牙齿/眼球贴图）

> **想把人物换成其他虚拟角色？** 直接看零基础保姆级手把手教程 👉 [**HOW_TO_CHANGE_AVATAR.md**](HOW_TO_CHANGE_AVATAR.md)（统一采用 **AI 生成多角度超清虚拟人路线**，含 Mac / Windows 基础命令、普通 Linux GPU 服务器与 Google Colab 双环境、12～15 张出图规范、硬件对比与排坑手册）。

---

## 演示效果（Live WebGL 2 · 144 FPS）

> 以下均为纯浏览器本地 WebGL 2 实时渲染截屏（无云端 GPU、Retina `HD 2×` 模式、稳定 **144 FPS**）：

![WebAvatar Expression Studio — 4K Front Portrait](docs/preview/demo_front.jpg)

| 4K 侧脸微毛孔与顺滑立体发丝（`Profile L`） | 实时 3D 微笑、真实牙齿与动态笑纹（`3/4 Left · Smile`） |
| :---: | :---: |
| ![WebAvatar 4K Side Profile](docs/preview/demo_profile.jpg) | ![WebAvatar 3/4 Smile Expression](docs/preview/demo_smile.jpg) |

---

## 一、项目结构与架构说明

```text
WebAvatar/
├── LICENSE                               # 开源协议（允许商用；禁止 Anthropic 员工及任何 Claude 模型使用）
├── README.md                             # 项目总览、演示效果、架构说明与部署文档
├── HOW_TO_CHANGE_AVATAR.md               # 零基础保姆级换人教程（Mac/Windows + 普通GPU服务器/Colab）
├── docs/preview/                         # README 实时渲染效果预览图
├── server.mjs                            # 零依赖 Node.js 本地静态服务（默认 127.0.0.1:8080，禁缓存）
├── assets/                               # 离线重建原始素材目录（不参与线上前端部署）
│   ├── portrait_neutral.jpg              # 1024×1024 中性正脸棚拍主图
│   ├── portrait_eyes_closed.jpg          # 同机位像素对齐闭眼参考图（监督上眼睑与睫毛）
│   ├── portrait_smile_open.jpg           # 同机位像素对齐露齿笑参考图（监督牙齿与笑纹）
│   ├── mv_4k/                            # 12 视角超清棚拍多角度图（含正/侧/后/5个头顶俯拍 + cameras_mv.json）
│   └── mv_refs/                          # 13 视角 3D 轮廓定位参考渲染图（用于生成与对齐校验）
├── scripts/                              # 云端/本地 Linux CUDA GPU 完整离线重建流水线（统一采用 AI 多视角 4K 路线）
│   ├── run_new_avatar_multiview.sh       # 【推荐】任意 AI 多角度超清虚拟人物（12–15 张）一键重建总控脚本
│   ├── run_multiview_4k.sh               # 带预设 cameras_mv.json 的高精度多视角 4K 重建脚本
│   ├── 00_setup_env.sh                   # 安装依赖、克隆 HumanOrbit/GNM、修补环境并拉取轻量化权重（自动跳过 Wan2.1）
│   ├── 01b_superres_inputs.py            # 纯 PyTorch Real-ESRGAN x4 超分（正脸 4K + 表情图 2K，原生 2K/4K 自动直通）
│   ├── 02_vggt_cameras.py                # OOM 安全版 VGGT-1B 多视角相机内外参 + 前景点云恢复
│   ├── 02b_align_multiview_cameras.py    # 2× 超分 + BiRefNet 软抠图 + 6 自由度可微相机精配准 + 24 视角轮廓锚点
│   ├── 03_fit_gnm_v4.py                  # GLR 729 点 / GMR + 多视角 GNM v4 联合优化（含闭眼/微笑表情拟合）
│   ├── 04_export_base_rig.py             # OpenXRConversion v4 导出 16 组全幅度表情基与 4 骨骼基础 Rig
│   ├── 05_bake_uv_textures.py            # GPU 双三次采样烘焙 4K 平衡正/侧脸皮肤与全头头发/高精细 4K 微毛孔与发丝法线/2K PBR/动态表情/1K 牙齿眼球
│   ├── 06_train_hybrid_3dgs.py           # 原生 2K 监督深度对齐各向异性 SH-1 发丝 3DGS 训练（默认剔除衣领高斯、外突毛刺与 SH-1 色偏）+ 打包导出
│   ├── 07_local_polish_mv4k.py           # 【零 GPU 本地精修】用 mv_4k + cameras_mv.json 25 秒重烘 4K 侧脸毛孔/法线，并精洗 3DGS 头发/衣领噪点
│   ├── 08_fix_ears_textures.py           # 【零 GPU 本地修复】形态学闭运算修补前耳甲腔黑缝 + 严格后向耳廓修复（不误伤颞部头发）+ 重生成 4K 法线/PBR
│   └── 09_reconstruct_mv_hair.py         # 【零 GPU 本地重建】12 视角 32 角度 Gabor 方向场 + 160³ 视觉外壳 + 40k RK2 追踪发丝 + 4 顶点头皮锚点导出
└── public/                               # 可直接独立部署的 100% 纯静态前端目录
    ├── index.html                        # Studio 主页面布局（含 Back 3/4 L/R、Top Crown 视角与 Fine 3D Hair / 3DGS / 4K UV 切换）
    ├── css/
    │   └── studio.css                    # 暗色专业工作台样式
    ├── js/
    │   ├── app.js                        # 状态管理、交互控制、12 表情预设、14s 关键帧时间轴与相机轨道
    │   ├── rig.js                        # GNM v4 16 表情基双侧混合 + 4 骨骼层级 LBS + 三角形局部坐标系
    │   ├── renderer.js                   # WebGL 2 多通道渲染器（4K PBR 皮肤、耳廓 SSS、实时顶点纹理 texVertPos + 备选 SH-1 3DGS）
    │   ├── hair.js                       # 多视角照片烘焙 3D 头发外壳 + 40k Gabor 微发丝 + 实时 4 顶点头皮锚点 GPU 渲染器
    │   ├── sortWorker.js                 # Web Worker 线程 O(N) 16-bit 基数深度排序
    │   └── webcam.js                     # MediaPipe Face Landmarker 浏览器端实时摄像头驱动
    └── assets/                           # 当前加载的数字人运行时资产包（换人只需替换此目录）
        ├── avatar_meta.json              # 角色元数据（GNM v4）、二进制索引、骨骼、表情基与手柄 ID（7.0 KB）
        ├── avatar_bundle.bin             # 二进制紧凑资产（3.2 MB：17,821 顶点、UV、LBS、16 表情基、8,967 精洗 SH-1 头发高斯）
        ├── hair_meta.json                # 精细 3D 头发元数据（version 3，hasScalpAnchors: true，3.0 KB）
        ├── hair_groom.bin                # 多视角头发外壳（59,485 顶点 / 118,030 面）+ 40,000 根 Gabor 发丝 + 4 顶点头皮锚点（9.8 MB）
        ├── tex_hair_shell.jpg            # 2048×2048 多视角照片烘焙头发外壳颜色贴图（993 KB）
        ├── tex_hair_shell_norm.jpg       # 2048×2048 头发微发丝切线空间法线贴图（1.8 MB）
        ├── tex_skin_neutral.jpg          # 4096×4096 4K 多视角皮肤与头皮贴图（已修复双耳背面与耳甲腔，2.8 MB）
        ├── tex_skin_normal.jpg           # 4096×4096 4K 切线空间微毛孔与发丝法线贴图（5.7 MB）
        ├── tex_skin_roughness.jpg        # 2048×2048 2K 粗糙度 / 次表面散射 / 微空腔 PBR 贴图（595 KB）
        ├── tex_skin_eyes_closed.jpg      # 2048×2048 2K 动态闭眼眼睑 UV 贴图（556 KB）
        ├── tex_skin_smile_open.jpg       # 2048×2048 2K 动态微笑鱼尾纹/法令纹 UV 贴图（551 KB）
        ├── tex_teeth.jpg                 # 1024×1024 牙齿与牙龈 UV 贴图（222 KB）
        ├── tex_eye_left.jpg              # 1024×1024 左眼球照片 UV 贴图（123 KB）
        ├── tex_eye_right.jpg             # 1024×1024 右眼球照片 UV 贴图（119 KB）
        └── iris_tex.png                  # 备用虹膜纹理（60 KB）
```

### 核心渲染管线（WebGL 2）

1. **CPU 变形（`rig.js`，约 0.4 ms/帧，静止帧自动跳过）**：
   - 将 16 组 OpenXR 表情基按 `L / Both / R` 对称遮罩叠加到 17,821 个 GNM v4 顶点；
   - 执行 4 骨骼层级 LBS（`neck → head → left_eye / right_eye`）；
   - 按与 PyTorch 训练完全一致的公式计算 35,324 个三角面片局部坐标系 $(\mathbf{T}, \mathbf{R}, k)$，写入 `RGBA32F` 纹理。
2. **Pass 0 — GPU MRT 预计算（`renderer.js`）**：
   - 单张全屏小纹理（`512 × ceil(G/512)`）以线性缓存友好方式，每个高斯仅计算 1 次世界变换、3D→2D EWA 协方差投影（头发 `eps2d = 0.055`、单点上限 `14 mm`）、`SH-1` 视角相关色彩与 Kajiya-Kay 各向异性发丝光泽，输出至半精度 `RGBA16F` 缓存。
3. **Pass 1 — 4K PBR 纹理 GNM 网格（写深度缓冲并同步上传实时顶点纹理）**：
   - 绘制无缝 UV 拆分网格（17,667 顶点）：4K 平衡多视角皮肤与头皮贴图（**负 Mip 偏移 `-0.35 / -0.55` + 防振铃 4-tap CAS 自适应锐化**，双耳区域强制剔除 `isBakedHair` 并增强耳廓暖色 SSS 透光；领口由 4K UV 网格无缝呈现）+ 2K 实时闭眼/微笑贴图 + 1K 真实 3D UV 牙齿与口腔阴影 + 1K 照片眼球（可一键切换解析双球体角膜折射 Shader）；
   - 同时将实时形变后的 `rig.deformedVerts` 写入 `256 × ceil(V/256)` 的 `RGBA32F` 纹理 `texVertPos`，供头发着色器实时读取。
4. **Pass 2 — 头发渲染（顶部按钮可在 `Fine 3D Hair` / `3DGS Hair` / `4K UV Hair` 之间循环切换）**：
   - **`Fine 3D Hair`（默认，`hair.js`）**：
     - **Subpass A（不透明发壳核心）**写深度保证准确遮挡；**Subpass B（发际线/耳缘/后颈羽化边缘）**透明混合融入 4K UV 头皮；**Subpass C（40,000 根 RK2 Gabor 追踪 3D 微发丝）**以视角对齐丝带展开并做 Frostbite/Unreal 子像素抗锯齿 coverage clamping，配双瓣 Marschner / Kajiya-Kay 各向异性高光。
     - 全部外壳顶点与发丝根部通过 **4 顶点头皮高斯平滑锚点**（排除前脸五官与外耳，`σ = 15 mm`）在 GPU 中实时 `texelFetch(u_vertPosTex)` 跟随 `blink`、`brow_lift`、`brow_knit`、`smile_open` 等表情形变与颈头 LBS 旋转，零冻结、零滞后。
   - **`3DGS Hair`（备选/回退）**：结合后台 `sortWorker.js` 异步 16-bit 基数排序索引叠加 **8,967 个** 精洗后的 SH-1 立体发丝高斯（当新角色尚未生成 `hair_groom.bin` 时自动回退至此模式）。

---

## 二、本地运行与使用指南

### 1. 启动本地服务

环境要求：**Node.js >= 18**（零 `npm install` 依赖）。

```bash
git clone https://github.com/myliguanqi/WebAvatar.git
cd WebAvatar
node server.mjs
```

打开浏览器访问：**http://127.0.0.1:8080**

指定其他端口：

```bash
PORT=3000 node server.mjs
```

### 2. 界面功能与快捷键

- **顶部栏**
  - **视图模式**：`Portrait`（4K 多视角混合照片级）/ `Rig`（GNM v4 泥塑网格 + 程序化折射眼球）/ `Wire`（拓扑线框）
  - **`HD 2×` / `Fast 1.25×`**：切换原生 Retina 2× 超清与轻量 1.25× 渲染
  - **`Eyes: Photo` / `Eyes: Cornea`**：切换真实照片烘焙眼球 vs. 解析双球体角膜折射程序化眼球
  - **`Fine 3D Hair` / `3DGS Hair` / `4K UV Hair`**：一键循环切换「多视角外壳 + 40k Gabor 精细发丝」、「精洗 3DGS 立体发量」与「纯 4K UV 网格」对比验收
  - **`Webcam`**：调用本地摄像头 + MediaPipe Face Landmarker（自动按需加载）实时驱动表情、视线和头姿
  - **`↶` / `↷` / `Export`**：撤销（`Cmd/Ctrl+Z`）、重做（`Cmd/Ctrl+Shift+Z`）、导出当前姿态与关键帧 JSON
- **3D 视口交互**
  - **拖动画布空白处**：360° 自由环绕查看；**滚轮**或底部 `− / +` 缩放；**`Shift + 拖动`**（或中键）上下平移
  - **右上角相机预设**：`Head`、`Close-up`、`3/4 Left`、`3/4 Right`、`Profile L/R`、`Back 3/4 L/R`（检查双耳背面与发际）、`Back 180°`、`Top Crown`（头顶俯拍）
  - **面上 13 个交互手柄（`Handles` 开关）**：
    - 拖嘴角控制微笑、拖下巴控制张嘴、拖上唇控制嘟嘴、拖眉峰/眉心控制挑眉与皱眉、拖眼睑控制眨眼；
    - 拖**鼻梁**控制转头/点头，拖**额头**控制歪头；
    - 悬停手柄按 **`R`** 重置该项；开启 **`Mirror`** 时单侧拖拽自动左右镜像
  - **`Auto-Alive`**：开启后每 3–6 秒自动触发一次自然眨眼（其余帧零 CPU 消耗）
- **右侧面板（`Expressions`）**
  - **4×3 表情预设**：`Rest`、`Smile`、`Grin`、`Open`、`Round`、`Pucker`、`Frown`、`Scrunch`、`Squint`、`Raise`、`Knit`、`Blink`
  - **`Face` 页签**：支持 `L / Both / R` 不对称滑块调节（展开 `More Action Units` 可调全部 15 项微表情）
  - **`Gaze` 页签**：水平/垂直视线角度，勾选 **`Eyes follow camera`** 可让眼神自动追随相机
  - **`Head` 页签**：颈头层级 LBS 旋转（`Turn` / `Nod` / `Tilt`）
- **底部 14 秒关键帧时间轴**
  - 内置 **`Demo Reel`** 完整演示动画，点击 `▶`（或按 **`Space`** 空格键）播放/暂停；
  - 切到 **`Custom`** 模式，拖动时间指针调整表情后点击 **`Set key`** 打关键帧，自动生成平滑样条过渡动画。

---

## 三、部署指南

本项目前端（`public/`）是 **100% 纯静态文件**，不需要 GPU 服务器即可服务任意并发用户（所有计算在访问者本地浏览器 WebGL 2 运行）。

> **重要提示（摄像头权限）**：浏览器安全策略规定 `navigator.mediaDevices.getUserMedia` 仅在 **`https://`** 或 **`http://localhost` / `http://127.0.0.1`** 下可用。如果部署到公网域名并使用 `Webcam` 功能，请务必启用 **HTTPS**。

### 方式 1：静态托管平台（最省事，自带 HTTPS 与全球 CDN）

直接把 `public/` 目录设为发布根目录即可，无需任何构建命令：

- **Vercel**：
  ```bash
  npx vercel deploy public --prod
  ```
- **Cloudflare Pages**：连接仓库后设置 `Build output directory = public`、`Build command` 留空即可。
- **Netlify**：直接把 `public/` 文件夹拖到 Netlify Drop，或运行 `npx netlify deploy --dir=public --prod`。

### 方式 2：Nginx 自建服务器部署

将 `public/` 上传至服务器（如 `/var/www/humanorbit`），配置 Nginx：

```nginx
server {
    listen 443 ssl http2;
    server_name your-domain.com;

    ssl_certificate     /etc/letsencrypt/live/your-domain.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/your-domain.com/privkey.pem;

    root /var/www/humanorbit;
    index index.html;

    # 开启 gzip 压缩，avatar_bundle.bin (3.37 MB) 传输可进一步大幅压缩
    gzip on;
    gzip_types application/octet-stream application/json application/javascript text/css text/html;

    location /assets/ {
        add_header Cache-Control "public, max-age=604800, immutable";
    }

    location / {
        try_files $uri $uri/ /index.html;
    }
}
```

### 方式 3：Node.js / Docker 容器部署

1. 若直接用 `server.mjs` 对外网监听，将 `server.mjs` 最后一行 `'127.0.0.1'` 改为 `'0.0.0.0'`。
2. 极简 `Dockerfile` 示例：
   ```dockerfile
   FROM node:22-alpine
   WORKDIR /app
   COPY server.mjs ./
   COPY public ./public
   ENV PORT=8080
   EXPOSE 8080
   CMD ["node", "server.mjs"]
   ```
   ```bash
   docker build -t humanorbit-studio .
   docker run -d -p 8080:8080 humanorbit-studio
   ```

---

## 四、如何替换成其他人的模型

> 👉 完整零基础保姆级图文命令教程见 [**HOW_TO_CHANGE_AVATAR.md**](HOW_TO_CHANGE_AVATAR.md)。

### 场景 A：已有打包好的新角色资产（`*_export_4k_hair.zip`）

先清理旧角色的精细头发文件（避免新人物误戴旧角色的 `hair_groom.bin`），再解压覆盖 `public/assets/` 并强制刷新浏览器（`Cmd/Ctrl + Shift + R`）：

```bash
rm -f public/assets/hair_meta.json public/assets/hair_groom.bin \
      public/assets/tex_hair_shell.jpg public/assets/tex_hair_shell_norm.jpg
unzip -o /path/to/new_person_export_4k_hair.zip -d ./public/assets/
```

删掉旧 `hair_*` 后前端会自动回退至新角色自带的 **`3DGS Hair`**；若要为新角色重建同款 **40k Gabor 精细头发 + 双耳修复**，见下方 Step 8 & Step 9。

如果想修改左上角显示的角色名，编辑 `public/assets/avatar_meta.json` 中的 `"name": "你的角色名"` 即可。

> **扩展为多角色下拉切换**：只需把不同人物放到 `public/assets/clara/`、`public/assets/person2/`，在 `app.js` 中把 `fetch('/assets/...')` 改为按当前角色目录加载，并把每个角色 `avatar_meta.json` 里的 `textures` 路径前缀改为对应子目录即可。

---

### 场景 B：从零用 AI 多角度超清图制作新虚拟人物（标准路线）

需要一台带 NVIDIA CUDA 的 GPU 环境（**推荐 RTX 4090 24GB 或 Google Colab A100 40GB**，Python 3.10–3.13，可用磁盘 ≥ 25 GB）。

> **关于模型权重**：开源公共权重（`VGGT-1B`、`Google GNM`、`BiRefNet` / `rembg`、`Real-ESRGAN`，约 **10 GB**）**刻意不存放在本地 Mac 目录**；将本项目的 [`scripts/`](scripts/) 文件夹上传到任意 Linux GPU 服务器或 Colab 后，`run_new_avatar_multiview.sh` 会自动调用 `00_setup_env.sh --skip-orbit-models` 拉取所需轻量化权重。

#### 第 0 步：准备 AI 生成多角度超清人像（12～15 张，最关键）

使用 AI 生成同一虚拟角色、**统一柔和棚拍光与纯深灰背景、大景深全头清晰（f/11 无虚化）、统一短发/束发与深色圆领上衣**的多角度高清图（≥ `1024×1024`）：

1. **正脸与同机位表情图（3 张）**：
   - `00_front.jpg`（必选）：严格正面、自然放松闭嘴、头顶留空、露出双耳与锁骨；
   - `expr_closed.jpg`（推荐）：固定机位像素对齐闭眼（用于消除眨眼拉伸）；
   - `expr_smile.jpg`（推荐）：固定机位像素对齐露齿微笑（用于烘焙真实 3D 牙齿与笑纹）。
2. **水平多角度（7 张）**：`01_left45`、`02_right45`、`03_left90`、`04_right90`、`05_left135`、`06_right135`、`07_back180`。
3. **头顶俯拍（4～5 张）**：`08_top_front`、`09_top_left`、`10_top_right`、`11_top_back`、`12_top_zenith`（确保头顶发缝清晰）。

---

#### 方式 1：一键全自动流水线（推荐）

将本地 [`scripts/`](scripts/) 目录与新虚拟人物的 `my_new_person/` 多角度图上传到 GPU 服务器（或 Colab）后，一行命令跑完 **轻量环境安装 → 软发丝抠图 → VGGT 相机标定 → GNM v4 拟合 → 4K 平衡多视角 UV 烘焙 → 精洗 SH-1 发丝 3DGS 训练 → 打包 zip**：

```bash
# 任意 AI 多角度虚拟人一键重建（约 8–14 分钟，仅需 25 GB 硬盘）
bash scripts/run_new_avatar_multiview.sh \
  --work-dir /root/work \
  --name "Alex" \
  --photos-dir /root/work/my_new_person \
  --neutral /root/work/my_new_person/00_front.jpg \
  --closed  /root/work/my_new_person/expr_closed.jpg \
  --smile   /root/work/my_new_person/expr_smile.jpg \
  --colab-download   # 若在 Colab 中运行可加此参数，完成后自动触发浏览器下载

# 若带有按 assets/mv_refs/cameras_mv.json 对齐生成的 12 视角 mv_4k 目录，也可使用：
WORK_DIR=/content/work AVATAR_NAME="Alex" bash scripts/run_multiview_4k.sh
```

---

#### 方式 2：分步手动执行（便于调试与检查中间结果）

每一阶段均已封装为独立脚本（默认工作目录 `WORK_DIR=/content/work`，可通过环境变量或 `--work_dir` 修改）：

| 步骤 | 本地脚本 | 作用与关键参数 | 典型耗时（A100 / 4090） |
| :--- | :--- | :--- | :--- |
| **Step 0** | [`scripts/00_setup_env.sh`](scripts/00_setup_env.sh) | 克隆 `otiek/HumanOrbit` & `google/GNM`、安装 `gsplat/rembg/ai-edge-litert`（保留系统 CUDA PyTorch）；搭配 `--skip-orbit-models` 仅拉取轻量化依赖 | ~1.5 分钟 |
| **Step 1b** | [`scripts/01b_superres_inputs.py`](scripts/01b_superres_inputs.py) | 纯 PyTorch `RealESRGAN_x4plus` 超分（正脸 4K、表情图 2K；原生 ≥ 1800px 的 2K/4K 生成图自动保真直通） | ~25 秒 |
| **Step 2** | [`scripts/02_vggt_cameras.py`](scripts/02_vggt_cameras.py) | 调用 `facebook/VGGT-1B`（跳过易 OOM 的 `fine_tracking`），恢复多视角内外参与前景点云 `vggt_cameras.npz` | ~20 秒 |
| **Step 2b** | [`scripts/02b_align_multiview_cameras.py`](scripts/02b_align_multiview_cameras.py) | 2× 超分 + `BiRefNet` 软发丝抠图 + 6 自由度可微 `gsplat` 相机精配准（IoU 0.89–0.96）+ 生成 24 视角 360° 轮廓锚点 | ~4–6 分钟 |
| **Step 3** | [`scripts/03_fit_gnm_v4.py`](scripts/03_fit_gnm_v4.py) | 用 `GLR/GMR` 检测 729 关键点并在多视角 + 像素对齐闭眼/微笑图上联合优化 GNM v4，输出 `gnm_fitted.npz` | ~3–5 分钟 |
| **Step 4** | [`scripts/04_export_base_rig.py`](scripts/04_export_base_rig.py) | 调用 GNM v4 原生 `OpenXRConversion.from_remote(V4).openxr_to_pca` 导出 16 组全幅度表情基 + 4 骨骼 LBS 权重 + 13 面部手柄顶点 | ~15 秒 |
| **Step 5** | [`scripts/05_bake_uv_textures.py`](scripts/05_bake_uv_textures.py) | GPU 双三次投影烘焙 8 张贴图（**平衡正/侧视角权重避免正脸压糊侧脸** + 高精细 `strength=11.5` 4K 微毛孔与发丝法线 + 2K PBR + 2K 闭眼/微笑 + 1K 牙齿与眼球） | ~90 秒 |
| **Step 6** | [`scripts/06_train_hybrid_3dgs.py`](scripts/06_train_hybrid_3dgs.py) | 原生 2K 监督训练深度对齐各向异性 SH-1 发丝 3DGS（多视角下**默认跳过衣领高斯、剔除外突毛刺/薄雾、暖色调无色偏 SH-1 量化**），打包导出 `<name>_export_4k_hair.zip` | ~3.5 分钟 |
| **Step 7（可选本地精修）** | [`scripts/07_local_polish_mv4k.py`](scripts/07_local_polish_mv4k.py) | **零 GPU 本地 CPU 精修**（Mac/Linux/Windows 通用）：若已有 `cameras_mv.json` 对齐的多视角图，约 25 秒重烘 4K 侧脸毛孔/法线（含耳廓收紧 `z_tol` 与领口 `cos^18` 融合）并按 UV 肤色掩码精洗 3DGS 头发/衣领高斯 | ~25 秒（CPU） |
| **Step 8（本地双耳修复）** | [`scripts/08_fix_ears_textures.py`](scripts/08_fix_ears_textures.py) | **零 GPU 本地修复**：形态学闭运算修补前耳甲腔黑缝 + 严格后向耳廓修复（不误伤颞部头发），重生成 4K 法线与 2K 粗糙度/SSS 贴图 | ~10 秒（CPU） |
| **Step 9（本地精细头发重建）** | [`scripts/09_reconstruct_mv_hair.py`](scripts/09_reconstruct_mv_hair.py) | **零 GPU 本地重建**：12 视角 32 角度 Gabor 方向场 + `160³` 视觉外壳 + 2K 照片烘焙 + 40,000 根 RK2 追踪发丝 + 4 顶点头皮锚点导出 `hair_groom.bin` | ~18 秒（CPU） |

将生成的 `<name>_export_4k_hair.zip` 传回本机并清理旧 `hair_*` 文件后解压到 `public/assets/`，如需进一步做本地零 GPU 精修、双耳修复与 40k Gabor 精细头发重建：

```bash
# Step 7：全套本地精修（自动备份原始资产至 avatars_backup/raw_before_polish，25 秒完成）
uv run --with numpy --with opencv-python-headless python3 scripts/07_local_polish_mv4k.py

# Step 8：双耳背面与耳甲腔修复（换新人物时务必指定独立的 --mv_dir 与 --backup_dir）
uv run --with numpy --with opencv-python-headless --with scipy --with pillow \
  python3 scripts/08_fix_ears_textures.py --mv_dir assets/mv_4k --backup_dir avatars_backup/before_fine_hair

# Step 9：多视角 3D 头发外壳 + 40,000 根 Gabor 发丝 + 实时 4 顶点头皮锚点重建
uv run --with numpy --with scipy --with scikit-image --with opencv-python-headless --with pillow \
  python3 scripts/09_reconstruct_mv_hair.py --mv_dir assets/mv_4k
```

强制刷新浏览器（`Cmd/Ctrl + Shift + R`）即可看到全新人物以 **4K 全脸+侧脸毛孔画质 + 顺滑精洗发丝 + 90–144 FPS** 实时运行！

#### 后续重建质量规范（已固化进 `05 / 06 / 07` 脚本与 `renderer.js`）
1. **正/侧视角平衡权重**：多视角存在时，正脸仅负责中心正面核心区域（`cos^7`, `min_cos=0.45`），`45° / 90°` 侧脸由对应高清侧视图主导烘焙，彻底杜绝正脸大倾角拉伸像素把侧脸涂糊。
2. **高精细 4K 微毛孔法线 + 全肤区微锐化**：4K 法线采用多尺度毛孔差分（`strength=11.5`）并先腐蚀有效 UV 边界再做掩码膨胀（杜绝接缝白边）；前端 `renderer.js` 对皮肤与发丝同时开启负 Mip 偏移与邻域钳位 4-tap CAS。
3. **衣领交还 4K UV，3DGS 仅负责干净发丝体积**：多视角模式下不生成/不保留衣领高斯（消除领口锯齿黑缝），导出/精修阶段严格剔除落于皮肤/额头/耳周/下后颈的杂点与外突毛刺，并对 `SH-1` 做无色偏暖发约束（消除发际线紫绿边）。

---

## 五、常见问题排查

| 现象 | 原因与解决方法 |
| :--- | :--- |
| 替换 `public/assets/` 后画面还是旧人物或戴着旧头发 | 浏览器缓存或未清理旧角色的 `hair_*` 文件；先删除旧 `hair_meta.json` / `hair_groom.bin` / `tex_hair_shell*.jpg` 并按 `Cmd/Ctrl + Shift + R` 强制刷新（必要时递增 `public/js/app.js` 中的 `?v=12` / `?v=14`） |
| 点击 `Webcam` 提示无权限或无法启动 | 请确认访问地址是 `http://127.0.0.1:8080`、`http://localhost:8080` 或 **`https://`** 公网域名；检查 macOS 系统设置 → 隐私与安全性 → 摄像头权限是否对浏览器开启 |
| 高分屏下感觉帧率不够高 | 点击顶部 **`HD 2×`** 切换为 **`Fast 1.25×`**；并确认 Chrome 已开启硬件加速（`chrome://settings/system`） |
| 换新人物后嘴唇/发际线有轻微错位 | 严格遵循作者原则：第 4 步 GNM 多视角拟合务必确认 729 点重投影中位误差 < 2 像素、表情图与主图像素级对齐，再跑第 5、6 步 |
| 侧脸发糊、缺乏毛孔纹理或像磨皮 | 常见于正脸权重过大压制了侧视图或法线增益过弱；最新版 [`05_bake_uv_textures.py`](scripts/05_bake_uv_textures.py) 已内置平衡权重与高精细 4K 法线；对已有带 `mv_4k/cameras_mv.json` 的模型可直接运行 [`07_local_polish_mv4k.py`](scripts/07_local_polish_mv4k.py) 25 秒本地重烘 |
| 头发毛躁成团、发际线紫边或领口出现锯齿黑缝 | 可先点顶部 **`3DGS Hair`** 切到 **`4K UV Hair`** 定位是否来自 3DGS 层；最新版 [`06_train_hybrid_3dgs.py`](scripts/06_train_hybrid_3dgs.py) 已默认剔除衣领高斯、毛刺与 SH-1 色偏；对已有资产直接运行 `07_local_polish_mv4k.py --skip_bake` 即可秒级精洗 |

---

## 开源协议（License）

本项目采用自定义宽松商用协议（详见 [`LICENSE`](LICENSE)）：

- **允许商用与自由使用**：免费授予个人及企业使用、复制、修改、合并、发布、分发、再授权及用于**商业用途**的权利（须保留版权与限制声明）。
- **附加禁止条款**：明确**禁止 Anthropic, PBC 及其员工/关联方**，以及**任何 Claude 系列模型/系统**（包括但不限于模型训练、微调、评测、数据集采集、推理、代码生成或产品集成）以任何形式使用本项目代码、3D 模型资产、贴图及文档。

---

## 参考开源项目与论文

- [google/GNM](https://github.com/google/GNM) — Google 开源参数化人头模型与感知套件（Apache 2.0）
- [otiek/HumanOrbit](https://github.com/otiek/HumanOrbit) — *HumanOrbit: 3D Human Reconstruction as 360° Orbit Generation* (CVPR 2026 Findings)
- [facebookresearch/multiview_hair_capture](https://github.com/facebookresearch/multiview_hair_capture) — Nam et al. *Strand-Accurate Multi-View Hair Capture* (CVPR 2019)：2D Gabor 方向场、3D 方向三角化与 RK2 发丝追踪
- [eth-ait/GaussianHaircut](https://github.com/eth-ait/GaussianHaircut) / [yimin-pan/hair-gs](https://github.com/yimin-pan/hair-gs) — 头发外壳与发丝对齐微纤维渲染范式（ECCV 2024 / BMVC 2024）
- [Vanessik/NeuralHaircut](https://github.com/Vanessik/NeuralHaircut) — *Neural Haircut: Prior-Guided Strand-Based Hair Reconstruction* (ICCV 2023)
- [nerfstudio-project/gsplat](https://github.com/nerfstudio-project/gsplat) — 高性能 CUDA 3D Gaussian Splatting 可微光栅化库
- [GaussianAvatars](https://github.com/ShenhanQian/GaussianAvatars) — 参数化网格三角面片局部坐标系绑定与继承范式
