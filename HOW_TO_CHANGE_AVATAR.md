# 零基础保姆级教程：怎么把 3D 人物换成另一个人？

> 这份教程专门按 **“把你当作第一次接触的小朋友、手把手一步一步来”** 来写。  
> 无论你本地用的是 **Mac 还是 Windows 电脑**，云端用的是 **Google Colab 还是普通 Linux GPU 服务器（AutoDL / 阿里云 / 腾讯云 / RunPod / 自建 Ubuntu 显卡机）**，下面都准备了**可以直接复制粘贴的基础命令**和逐行大白话解释！

---

## 一、先用 30 秒听懂：电脑是怎么把照片变成“会动的 3D 人”的？

你可以把做一个新的 3D 数字人，想象成 **搭三层乐高**：

1. **第一层（骨架和表情泥人）**：AI 看完你的多角度照片后，先用 Google 的 **GNM v4** 捏出一个和你长相一模一样的 3D 头骨泥人，并给它装上 16 组脸部肌肉（能笑、能眨眼、能张嘴、能转头、能转眼珠）。
2. **第二层（4K 全脸+侧脸皮肤、微毛孔法线与头发贴纸）**：把你拍的多角度高清照片平衡地贴到 3D 泥人的正脸、**左右侧脸**、耳朵、脖子、衣领、头顶和后脑勺上（正脸不再压糊侧脸，左右侧脸毛孔、耳廓和发缝都清清楚楚）。
3. **第三层（精洗立体真实发丝）**：因为头发比头骨厚、边上还有自然轮廓体积，最后用 **3DGS（3D 高斯泼溅）** 在头骨发区长出立体发丝，并自动剔除衣领噪点、额头杂毛与色偏，只保留顺滑自然的发量体积（领口直接交给 4K 贴纸，彻底告别领口锯齿黑缝）。

做完这三层，电脑会把所有东西打包成 **1 个约 8～12 MB 的 `.zip` 压缩包**（精洗后体积更小，约 10 MB 以内）。  
下载回自己电脑解压后，以后在网页里打开它 **完全不需要 GPU、不需要联网、每秒能跑 90～144 帧**！

---

## 二、第 0 步：用 AI 生成多角度超清虚拟人像（12～15 张）

本项目**统一采用 AI 生成多角度棚拍超清虚拟人物路线**（无需 77 GB Wan2.1，也无需真人实拍；仅需约 25 GB 磁盘空间即可在 8～14 分钟内重建出 4K 棚拍级数字人）。

### 需要生成的全部 12～15 张图清单

1. **基准正脸 + 2 张同机位表情图（3 张）**：
   - **`00_front.jpg`（必选，正脸中性主图）**：分辨率 ≥ `1024×1024`（原生 `2K` 更好），严格正面平视镜头、自然放松闭嘴、头顶留一点空隙并拍到锁骨/肩膀；纯深灰背景、均匀柔和正面棚拍光、短发或利落束发、深色圆领上衣。
   - **`expr_closed.jpg`（推荐，同机位闭眼图）**：以 `00_front.jpg` 为底图固定机位/光线/发丝，仅将双眼自然轻闭（用于消除眨眼拉伸）。
   - **`expr_smile.jpg`（推荐，同机位露齿笑图）**：以 `00_front.jpg` 为底图固定机位/光线/发丝，自然露齿微笑（用于烘焙真实 3D 牙齿与笑纹）。
2. **水平绕头 7 个角度（建议补齐 `05_left135`，避免左耳后缺视角）**：
   - `01_left45.jpg`（左转 45°）、`02_right45.jpg`（右转 45°）
   - `03_left90.jpg`（左正侧 90°）、`04_right90.jpg`（右正侧 90°）
   - `05_left135.jpg`（左后 135°）、`06_right135.jpg`（右后 135°）
   - `07_back180.jpg`（正后脑勺 180°）
3. **【千万别忘！】头顶俯拍 4～5 个角度**：
   > 如果漏掉俯拍视角，模型看不到头顶发缝和发旋，头顶就会模糊！
   - `08_top_front.jpg`（前上方 45° 俯拍）
   - `09_top_left.jpg`（左上方 45° 俯拍）、`10_top_right.jpg`（右上方 45° 俯拍）
   - `11_top_back.jpg`（后上方 45° 俯拍，可选但推荐）
   - `12_top_zenith.jpg`（正上方 70° 俯拍，完整露出头顶发缝与发旋）

> **进阶提示（参考轮廓对齐生成）**：如果希望 AI 生成的多角度图与 3D 头骨网格像素级对齐（后续还能直接跑 `07_local_polish_mv4k.py` 重烘 4K 侧脸），可参考本项目 [`assets/mv_refs/`](assets/mv_refs/) 中的 13 视角 3D 轮廓参考图 + `cameras_mv.json` 作为图生图构图引导！

---

### AI 生成选图的“6 个一定要”和“5 个千万别”

**6 个一定要：**
1. **高分辨率无压缩原图**：每张至少 `1024×1024`（`2048×2048` 更佳），保留清晰皮肤毛孔和单根发丝，**不要二次压缩**。
2. **全角度光线一致且均匀柔和**：统一柔和棚拍漫射光，避免半边亮半边死黑的强侧光。
3. **背景统一纯色且与发色/衣服有反差**：推荐纯深灰/中灰背景（与本项目 `assets/mv_4k/` 一致），不要花哨场景。
4. **尽量露出双耳与清晰侧脸**：两鬓轻顺到耳后，让耳朵轮廓和侧脸颊毛孔完整可见。
5. **大景深全头锐利（f/11 棚拍质感）**：prompt 中明确要求无景深虚化（no bokeh / sharp focus across entire head and ears），避免耳朵和后脑勺发丝被 AI 虚化。
6. **全组图严格保持同一身份、同一发型长度、同一件深色圆领上衣与领口高度**。

**5 个千万别：**
1. 千万别生成 **眼镜、帽子、大耳环、口罩或面部遮挡物**；
2. 千万别生成 **过肩长发盖住整片脖子和肩膀**（短发、利落盘发、低马尾 3D 还原度最高）；
3. 千万别 **漏掉 `05_left135` 或头顶俯拍的 4～5 张图**；
4. 千万别让 **`expr_closed` / `expr_smile` 与 `00_front` 发生头姿偏移或缩放变化**；
5. 千万别混入 **磨皮过度、油画感、强逆光彩边或不同衣领高度** 的废图。

---

### 素材文件夹结构（Mac 和 Windows 一模一样）

假设你要做的新虚拟人物叫 **`Xiaoming`（小明）**，在你的项目目录 `WebAvatar` 里新建一个文件夹 **`my_new_person`**，里面放进所有 `.jpg` 生成图：

```text
WebAvatar/
└── my_new_person/
    ├── 00_front.jpg          # 【必选】正脸中性棚拍主图（文件名必须排最前面！）
    ├── expr_closed.jpg       # 【推荐】同机位闭眼图（文件名带 closed）
    ├── expr_smile.jpg        # 【推荐】同机位露齿大笑图（文件名带 smile）
    ├── 01_left45.jpg         # 左 45°
    ├── 02_right45.jpg        # 右 45°
    ├── 03_left90.jpg         # 左正侧 90°
    ├── 04_right90.jpg        # 右正侧 90°
    ├── 05_left135.jpg        # 左后 135°
    ├── 06_right135.jpg       # 右后 135°
    ├── 07_back180.jpg        # 正后脑勺 180°
    ├── 08_top_front.jpg      # 头顶前上方俯拍
    ├── 09_top_left.jpg       # 头顶左上方俯拍
    ├── 10_top_right.jpg      # 头顶右上方俯拍
    ├── 11_top_back.jpg       # 头顶后上方俯拍
    └── 12_top_zenith.jpg     # 头顶正上方 70° 俯拍
```

---

## 三、需要什么电脑和 GPU 性能？

一定要分清楚 **“平时打开网页看 3D”** 和 **“把照片做成 3D 的那 10 分钟”**：

### 1. 自己本地电脑（打开网页看 3D、调表情、摄像头驱动）
- **Mac 或 Windows 普通笔记本就行，不需要独立显卡！**
- 只需要安装 **Node.js ≥ 18**（官网 https://nodejs.org/ 下载 LTS 长期支持版，一路点下一步安装）+ Chrome / Edge / Safari 浏览器。
- 每个做完的人物只占 **8～14 MB** 硬盘空间。

### 2. 重建训练用的 GPU 服务器（只需要临时用 10～15 分钟，跑完就关！）
重建必须使用 **Linux + NVIDIA CUDA 显卡**（不支持纯 CPU、不支持 Mac M 芯片跑 CUDA 训练）。

| GPU 型号 | 显存 | AI 多视角 4K 重建体验 | 需可用硬盘 | 典型耗时 | 大概费用 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A100（Colab / 云服务器）** | 40 GB / 80 GB | 极速流畅 | 约 25 GB | **约 10～14 分钟** | Colab 约 2～3 单元 / 云服务器约 ¥2～3 |
| **RTX 4090（AutoDL / 云 / 自建）** | 24 GB | **性价比之王，极快** | 约 25 GB | **约 8～12 分钟** | AutoDL 等平台约 ¥2/小时（**做 1 个人不到 ¥0.5！**） |
| **RTX 3090 / A10 / L4** | 24 GB | 稳定流畅 | 约 25 GB | 约 15～22 分钟 | AutoDL 约 ¥1.2～1.8/小时 |
| **T4 / RTX 3060** | 12～16 GB | 勉强可跑（加 `--max-gaussians 45000`） | 约 25 GB | 约 35～50 分钟 | 便宜或免费（慢且容易断） |

> **普通 Linux GPU 服务器系统要求**：Ubuntu 20.04 / 22.04 / 24.04，预装 **PyTorch 2.2+ & CUDA 12.1+（Python 3.10–3.13）**（AutoDL / 阿里云 / RunPod 选官方 PyTorch 镜像直接自带，无需手装显卡驱动！）。

---

## 四、第 1 步：在自己电脑上把脚本和照片打成 1 个 `.zip` 包

下面分别给出 **Mac** 和 **Windows** 的基础命令，**你用哪种电脑就只看对应的那一格！**

### 如果你用 Mac 电脑（打开「终端 Terminal」）
按 `Cmd + 空格` 搜「终端」回车，输入：

```bash
# 1. 进入项目文件夹
cd /path/to/WebAvatar

# 2. 把 scripts 文件夹和你的新照片文件夹 my_new_person 一起打成压缩包
zip -r new_person_upload.zip scripts my_new_person

# 3. 检查打包结果（能看到大小就成功了）
ls -lh new_person_upload.zip
```

### 如果你用 Windows 电脑（打开「PowerShell」）
按键盘 **`Win + X`** → 点 **「终端」** 或 **「Windows PowerShell」**（或者直接在项目文件夹空白处 **按住 `Shift` + 鼠标右键 → 「在此处打开 PowerShell 窗口」**）：

> 假设你把项目放在 `D:\Projects\WebAvatar`（如果不是这个路径，把下面的 `D:\Projects\WebAvatar` 换成你的实际路径即可！）

```powershell
# 1. 进入项目文件夹
cd D:\Projects\WebAvatar

# 2. 把 scripts 文件夹和你的新照片文件夹 my_new_person 一起打成压缩包
Compress-Archive -Path scripts, my_new_person -DestinationPath new_person_upload.zip -Force

# 3. 检查压缩包是否生成成功
dir new_person_upload.zip
```

> **Windows 偷懒法（不想敲命令）**：打开资源管理器进入 `WebAvatar` → 按住 `Ctrl` 同时点选 `scripts` 和 `my_new_person` 两个文件夹 → 右键 → **「压缩为 ZIP 文件」** → 改名叫 `new_person_upload.zip`！效果完全一样！

---

## 五、第 2 步：上传到 GPU 并运行重建（二选一：普通 Linux GPU 服务器 vs Google Colab）

下面提供 **两种 GPU 环境** 的完整手把手教程，**你用哪一种就看哪一节**：
- **👉 [途径一：普通 Linux GPU 服务器（AutoDL / 腾讯云 / 阿里云 / RunPod / 自己的 Ubuntu 显卡机）](#途径一普通-linux-gpu-服务器推荐性价比最高)**
- **👉 [途径二：Google Colab（网页免配置）](#途径二google-colab网页版)**

---

### 途径一：普通 Linux GPU 服务器（推荐，性价比最高！）

当你租好一台 Linux GPU 服务器（例如 AutoDL 的 **RTX 4090 / A100**，选 PyTorch 2.4+ / CUDA 12.1+ 镜像），平台会给你一段类似下面这样的登录信息：

```text
登录指令：ssh -p 38521 root@connect.westb.seetacloud.com
密码：Abc123456
```

先花 10 秒记住这 3 个词怎么拆开用：
- **用户名**：`root`（`@` 前面的字）
- **服务器地址**：`connect.westb.seetacloud.com`（`@` 后面的字，有时是一串数字 IP 如 `123.45.67.89`）
- **端口号**：`38521`（`-p` 后面的数字；如果是默认 22 端口通常不写）

> **超级容易踩的小坑提醒**：
> - `ssh` 登录时，端口号参数是 **小写 `-p`**；
> - `scp` 上传/下载文件时，端口号参数是 **大写 `-P`**！

---

#### 1. 把 `new_person_upload.zip` 上传到 GPU 服务器（在你自己的电脑上敲！）

把下面命令里的 **`38521`** 和 **`root@你的服务器地址`** 换成你自己的，回车后输入服务器密码（**输密码时屏幕上什么都不会显示，不是键盘坏了，正常输完直接按回车！**）：

- **Mac 终端上传命令：**
  ```bash
  scp -P 38521 /path/to/WebAvatar/new_person_upload.zip root@你的服务器地址:/root/
  ```

- **Windows PowerShell 上传命令：**
  ```powershell
  scp -P 38521 D:\Projects\WebAvatar\new_person_upload.zip root@你的服务器地址:/root/
  ```

> **提示**：如果是 AutoDL 服务器，也可以直接在网页里点 **「JupyterLab」**，把 `new_person_upload.zip` 像拖微信文件一样直接拖进 `/root/autodl-tmp/` 目录里，连 `scp` 都省了！

---

#### 2. 登录进 GPU 服务器（Mac 和 Windows 命令一模一样！）

在 Mac 终端或 Windows PowerShell 里敲：

```bash
ssh -p 38521 root@你的服务器地址
```

首次连接会问 `Are you sure you want to continue connecting (yes/no)?`，输入 **`yes`** 回车，再输入密码回车。  
看到提示符变成类似 `root@autodl-container:~#` 就登录成功了！

---

#### 3. 登录进去后，先做 3 个 10 秒基础检查（在服务器里敲！）

```bash
# 检查 1：确认显卡正常（应看到 RTX 4090 / A100 等型号和显存）
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# 检查 2：看哪个目录硬盘最大！（AutoDL 通常是 /root/autodl-tmp 最大，普通服务器通常是 /root 或 /data）
df -h

# 检查 3：装好 unzip / git / tmux（如果系统还没装的话，几秒钟搞定）
apt-get update -qq && apt-get install -y -qq unzip git wget tmux
```

---

#### 4. 解压并修复换行符（防止 Windows 打包带进来的换行符报错！）

下面命令默认把工作目录建在 **`/root/work`**。  
**如果你用的是 AutoDL**，建议把下面所有 `/root/work` 改成数据盘 **`/root/autodl-tmp/work`**（空间更大、不占系统盘）！

```bash
# 1. 创建工作目录并把压缩包解压进去
mkdir -p /root/work
unzip -o -q /root/new_person_upload.zip -d /root/work/

# 2. 【Windows 用户必跑这 1 行！】把可能带进来的 Windows 换行符转为 Linux 格式，并赋予运行权限
sed -i 's/\r$//' /root/work/scripts/*.sh
chmod +x /root/work/scripts/*.sh

# 3. 检查照片有没有解压好
ls -lh /root/work/my_new_person/
```

---

#### 5. 开一个 `tmux` 防断连后台窗口，一键开跑！（最稳的用法）

> **为什么要开 `tmux`？**  
> 如果直接运行，万一中途你电脑息屏或 Wi-Fi 闪断，服务器里的训练也会跟着中断！开了 `tmux`，哪怕把你电脑直接关机，服务器也会稳稳帮你把 3D 人物算完！

```bash
# 创建一个叫 avatar 的后台会话窗口
tmux new -s avatar
```

进入 `tmux` 后，把下面一键重建命令复制进去按回车即可！

- **国内 GPU 服务器（如 AutoDL / 阿里云 / 腾讯云）建议先加这一行国内镜像加速，下载模型快 10 倍：**
  ```bash
  export HF_ENDPOINT=https://hf-mirror.com
  ```

- **AI 多视角超清虚拟人一键重建（约 8～14 分钟，无需下载 77 GB Wan2.1）**
  ```bash
  PYTHONUNBUFFERED=1 bash /root/work/scripts/run_new_avatar_multiview.sh \
    --work-dir /root/work \
    --name "Xiaoming" \
    --photos-dir /root/work/my_new_person \
    --neutral /root/work/my_new_person/00_front.jpg \
    --closed  /root/work/my_new_person/expr_closed.jpg \
    --smile   /root/work/my_new_person/expr_smile.jpg \
    2>&1 | tee /root/work/run.log
  ```
  *(注：如果没有生成闭眼图或笑脸图，把对应的 `--closed ...` 或 `--smile ...` 那一行删掉即可；16GB 小显存显卡可以多加一行 `--max-gaussians 45000`；若带预设 `cameras_mv.json`，也可改跑 `scripts/run_multiview_4k.sh`)*

**`tmux` 最常用的 3 个小操作（小朋友也能秒记）：**
- **暂时离开去看别的（程序在后台继续跑）**：先按 **`Ctrl + B`**，松开手，再按一下 **`D`**。
- **随时连回来看看跑完了没**：先 `ssh` 登录服务器，然后敲：
  ```bash
  tmux attach -t avatar
  ```
- **怎么知道全部跑完了？** 看到最后出现这一行就大功告成了：
  ```text
  === [NEW-MV] ALL DONE! Exported: /root/work/xiaoming_export_4k_hair.zip ===
  ```

---

#### 6. 把成品压缩包下载回你的自己电脑（在自己电脑的终端 / PowerShell 里敲！）

退出服务器（或新开一个本地终端窗口），把服务器里生成的 **`xiaoming_export_4k_hair.zip`** 拉回本地：

- **Mac 终端下载命令：**
  ```bash
  scp -P 38521 root@你的服务器地址:/root/work/xiaoming_export_4k_hair.zip ~/Downloads/
  ```

- **Windows PowerShell 下载命令：**
  ```powershell
  scp -P 38521 root@你的服务器地址:/root/work/xiaoming_export_4k_hair.zip "$env:USERPROFILE\Downloads\"
  ```

---

#### 7. 【超级重要！省钱必做】关掉 GPU 服务器！

确认你本地「下载」文件夹里已经有了 `xiaoming_export_4k_hair.zip`（约 8～14 MB）后：
- 去 AutoDL / 阿里云 / 腾讯云 / RunPod 的网页控制台，直接点 **「关机」** 或 **「释放/销毁实例」**，立刻停止按小时扣费！

---

### 途径二：Google Colab（网页版）

如果你不想用 SSH，只想用浏览器点点点，直接用 Google Colab：

1. 打开 **https://colab.research.google.com/** → **「新建笔记本」**。
2. 菜单栏点 **「代码执行程序」→「更改运行时类型」→ 选 `A100 GPU`（或 `L4 GPU`）→「保存」** → 点右上角 **「连接」**。
3. 点左侧边栏的 **文件夹图标 📁**，把你刚才打好的 **`new_person_upload.zip`** 直接拖进左侧空白处（`/content/` 里），等左下角上传进度圈转完。
4. 在代码格子里粘贴下面命令，按 **`Shift + 回车`** 开跑：

```bash
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
!mkdir -p /content/work && unzip -o -q /content/new_person_upload.zip -d /content/work/
!sed -i 's/\r$//' /content/work/scripts/*.sh && chmod +x /content/work/scripts/*.sh
!PYTHONUNBUFFERED=1 bash /content/work/scripts/run_new_avatar_multiview.sh \
  --work-dir /content/work \
  --name "Xiaoming" \
  --photos-dir /content/work/my_new_person \
  --neutral /content/work/my_new_person/00_front.jpg \
  --closed  /content/work/my_new_person/expr_closed.jpg \
  --smile   /content/work/my_new_person/expr_smile.jpg \
  --colab-download
```

5. 跑完后浏览器会自动下载 `xiaoming_export_4k_hair.zip`。如果浏览器拦住了下载，新增一个代码格运行：
   ```python
   from google.colab import files
   files.download('/content/work/xiaoming_export_4k_hair.zip')
   ```
6. **【立刻关机省钱】**：确认文件下载到本地后，点顶部 **「代码执行程序」→「断开连接并删除运行时」→ 点「是」**，直到右上角恢复为「连接 / 重新连接」才算彻底关闭！

---

#### 跑的过程中怎么看它正不正常？（普通服务器和 Colab 通用）

屏幕会依次打印这 6 步，一步步走下去就是正常的：
1. `=== [00] SETUP WORKSPACE ===`（约 1.5 分钟）：自动装依赖包与 Google GNM。
2. `=== [NEW-MV] Segmenting & framing multi-angle photos ===`（约 30 秒）：自动给每张照片做发丝级抠图。
3. `=== [02] VGGT-1B CAMERA RECOVERY ===`（约 20 秒）：自动算出每张照片的 3D 机位。
4. `=== [03] ... MULTI-VIEW PYTORCH JOINT GNM v4 FITTING ===`（约 3～5 分钟）：逐张找 729 个五官点拟合头骨（CPU 推理约 30 秒打印一行 `orbit_00x: median sigma=...`，**不是卡死了，别中断！**）。
5. `=== [05] BAKE 4096px 4K PBR SKIN ===`（约 1 分钟）：按平衡正/侧视角权重烘焙 4K 全脸+侧脸皮肤/头发 + 高精细 4K 微毛孔法线 + 2K 闭眼/微笑 + 1K 牙齿/眼球贴图。
6. `=== [06] TRAINING SH-1 ANISOTROPIC HAIR 3DGS ===`（约 3～4 分钟）：GPU 训练发丝 3DGS，导出时自动剔除衣领高斯、外突毛刺/薄雾并抑制 SH-1 紫绿边，打包导出 `.zip`！

---

## 六、第 3 步：把新人物装回自己电脑，打开网页验收！（Mac / Windows 双版本）

现在你的「下载」文件夹里已经有 `xiaoming_export_4k_hair.zip` 了。接下来只需要 30 秒把它换进本地网页！

### 如果你用 Mac 电脑（终端）

```bash
# 1. 进入项目目录
cd /path/to/WebAvatar

# 2. 先给旧人物 Clara 留一份备份（包含精细头发文件，以后 1 秒还能切回来）
mkdir -p avatars_backup/clara
cp -f public/assets/* avatars_backup/clara/

# 3. 清理旧人物的精细头发资产（非常重要！否则新人物会误戴 Clara 的头发）
rm -f public/assets/hair_meta.json public/assets/hair_groom.bin \
      public/assets/tex_hair_shell.jpg public/assets/tex_hair_shell_norm.jpg

# 4. 校验新人物压缩包完不完整（看到 No errors detected 就对了）
unzip -t ~/Downloads/xiaoming_export_4k_hair.zip

# 5. 解压覆盖到 public/assets/（换成新人物！未重建精细头发时会自动回退到新人物的 3DGS Hair）
unzip -o ~/Downloads/xiaoming_export_4k_hair.zip -d public/assets/

# 6. 给新人物也存一份备份，方便以后随时切换
mkdir -p avatars_backup/xiaoming
cp -f public/assets/* avatars_backup/xiaoming/

# 7. 启动本地网页服务（如果已经在运行就不用重复启动）
node server.mjs
```

---

### 如果你用 Windows 电脑（PowerShell）

> 先确认已经装好 Node.js：在 PowerShell 敲 `node -v`，只要打印出 `v18.x` / `v20.x` / `v22.x` 就装好了（没装的话去 https://nodejs.org/ 下载安装后重开 PowerShell）。

```powershell
# 1. 进入你的项目目录（把 D:\Projects\WebAvatar 换成你自己的实际路径）
cd D:\Projects\WebAvatar

# 2. 先给旧人物 Clara 留一份备份（以后 1 秒还能切回来）
New-Item -ItemType Directory -Force -Path avatars_backup\clara | Out-Null
Copy-Item -Path public\assets\* -Destination avatars_backup\clara\ -Force

# 3. 清理旧人物的精细头发资产（非常重要！否则新人物会误戴 Clara 的头发）
Remove-Item -Force -ErrorAction SilentlyContinue public\assets\hair_meta.json, public\assets\hair_groom.bin, public\assets\tex_hair_shell.jpg, public\assets\tex_hair_shell_norm.jpg

# 4. 把下载回来的新人物解压覆盖进 public\assets\
Expand-Archive -Path "$env:USERPROFILE\Downloads\xiaoming_export_4k_hair.zip" -DestinationPath public\assets\ -Force

# 5. 给新人物也留一份备份，方便以后随时切换
New-Item -ItemType Directory -Force -Path avatars_backup\xiaoming | Out-Null
Copy-Item -Path public\assets\* -Destination avatars_backup\xiaoming\ -Force

# 6. 启动本地网页服务（这个窗口不要关，一关网页就打不开了！）
node server.mjs
```

> **Windows 如果想换端口启动（比如 8080 被占用了）**：
> ```powershell
> $env:PORT=3000; node server.mjs
> ```
> 然后浏览器打开 `http://127.0.0.1:3000/` 即可！

---

### 打开浏览器验收！

1. 打开 Chrome / Edge / Safari，访问：**http://127.0.0.1:8080/**
2. 一定要按一次**强制刷新**清除旧缓存：
   - **Mac**：`Cmd + Shift + R`
   - **Windows**：`Ctrl + Shift + R`
3. 按顺序检查这 6 项：
   - 左上角名字变成 **`Xiaoming`**（想改成中文名，用记事本打开 `public/assets/avatar_meta.json`，把 `"name": "Xiaoming"` 改成 `"name": "小明"` 保存刷新即可）；
   - 右上角视角菜单依次点 **`Head`** → **`Close-up`** → **`Profile L`** → **`Profile R`** → **`Back 180°`** → **`Top Crown`**（重点确认左右侧脸颊毛孔清晰不发糊、领口干净无黑缝、头顶发缝与后脑勺顺滑）；
   - 点顶部 **`Fine 3D Hair`** 按钮循环切换 **`Fine 3D Hair`** / **`3DGS Hair`** / **`4K UV Hair`** 做对比（删除旧 `hair_*` 后会自动使用新人物自带的 `3DGS Hair`，也可按下面步骤在本地为新人物重建 40k Gabor 精细头发）；
   - 右侧点 **`Smile`**、**`Grin`**、**`Open`**、**`Blink`**，看闭眼和牙齿效果；
   - 点底部 **`▶`** 播放 14 秒自动演示动画；
   - 点顶部 **`Webcam`** 试试用自己的脸实时驱动这个新 3D 人物！

---

### （推荐沿用）本地零 GPU 一键精修：去杂毛、消领口黑缝、补 4K 侧脸毛孔

最新云端脚本（`05_bake_uv_textures.py` / `06_train_hybrid_3dgs.py`）已经默认内置了平衡正/侧视角权重、高精细 4K 法线和精洗导出。  
如果你手里是**旧版导出的资产包**，或者有带 `cameras_mv.json` 的棚拍多角度图（如 `assets/mv_4k/`），无需再开 GPU，**在本机 CPU 上 25 秒就能跑完精修**（脚本会自动先把原文件备份到 `avatars_backup/raw_before_polish/`）：

**Mac / Linux 终端：**
```bash
cd /path/to/WebAvatar

# 1. 有对齐好的 mv_4k/cameras_mv.json：重烘 4K 侧脸毛孔与法线 + 精洗 3DGS 头发/衣领高斯
uv run --with numpy --with opencv-python-headless python3 scripts/07_local_polish_mv4k.py

# 2. 若没有预设 cameras_mv.json：仅精洗 3DGS 杂毛/衣领黑缝/发际线色偏（约 3 秒）
uv run --with numpy --with opencv-python-headless python3 scripts/07_local_polish_mv4k.py --skip_bake
```

**Windows PowerShell：**
```powershell
cd D:\Projects\WebAvatar

# 若本机装了 uv：
uv run --with numpy --with opencv-python-headless python scripts/07_local_polish_mv4k.py --skip_bake
# 或直接用已装 numpy + opencv-python-headless 的 python：
python scripts/07_local_polish_mv4k.py --skip_bake
```

跑完后回浏览器按 **`Cmd + Shift + R`**（Windows 按 **`Ctrl + Shift + R`**）即可看到精修后的顺滑发丝与清晰侧脸！

---

### （可选升级）本地零 GPU：双耳背面修复 + 40,000 根 Gabor 精细 3D 头发重建

如果新人物有对齐好的多视角图和 `cameras_mv.json`（例如 `assets/mv_4k_xiaoming/`），可以直接在本地 CPU（约 30 秒，无需 CUDA）运行以下两步，得到同款 **干净双耳背面 + 多视角 3D 发壳 + 40,000 根 Gabor 发丝 + 4 顶点头皮实时锚点**：

```bash
# 1. 修复双耳背面与耳甲腔黑缝（务必为新人物指定独立的 --backup_dir，避免读到 Clara 的备份）
uv run --with numpy --with opencv-python-headless --with scipy --with pillow \
  python3 scripts/08_fix_ears_textures.py \
  --mv_dir assets/mv_4k_xiaoming \
  --backup_dir avatars_backup/xiaoming_raw

# 2. 基于新人物多视角图重建 3D 头发外壳 + 40,000 根 Gabor 发丝 + 实时头皮锚点
uv run --with numpy --with scipy --with scikit-image --with opencv-python-headless --with pillow \
  python3 scripts/09_reconstruct_mv_hair.py \
  --mv_dir assets/mv_4k_xiaoming

# 3. 把包含精细头发的新人物完整资产再备份一份，方便 1 秒切回
mkdir -p avatars_backup/xiaoming_fine_hair
cp -f public/assets/* avatars_backup/xiaoming_fine_hair/
```

> **提示**：若新人物发色差异很大（如金发/银白发）或分缝位置不同，可在 `scripts/09_reconstruct_mv_hair.py` 中微调 `compute_fg_and_hair_masks` 的发色/亮度阈值及 `build_coarse_flow` 的分缝起止点。

---

## 七、怎么在“旧人物 Clara”和“新人物”之间 1 秒来回切换？

> 切换前先清空旧的 `hair_*` 文件，防止两个人物的精细头发混用（若两边都有各自的 `hair_*`，直接整目录覆盖即可）。

**Mac 终端：**
```bash
# 切回 Clara：
rm -f public/assets/hair_meta.json public/assets/hair_groom.bin public/assets/tex_hair_shell*.jpg
cp -f ./avatars_backup/clara/* ./public/assets/

# 切回 Xiaoming：
rm -f public/assets/hair_meta.json public/assets/hair_groom.bin public/assets/tex_hair_shell*.jpg
cp -f ./avatars_backup/xiaoming/* ./public/assets/
```

**Windows PowerShell：**
```powershell
# 切回 Clara：
Remove-Item -Force -ErrorAction SilentlyContinue .\public\assets\hair_meta.json, .\public\assets\hair_groom.bin, .\public\assets\tex_hair_shell.jpg, .\public\assets\tex_hair_shell_norm.jpg
Copy-Item -Path .\avatars_backup\clara\* -Destination .\public\assets\ -Force

# 切回 Xiaoming：
Remove-Item -Force -ErrorAction SilentlyContinue .\public\assets\hair_meta.json, .\public\assets\hair_groom.bin, .\public\assets\tex_hair_shell.jpg, .\public\assets\tex_hair_shell_norm.jpg
Copy-Item -Path .\avatars_backup\xiaoming\* -Destination .\public\assets\ -Force
```

复制完后去浏览器按 **`Cmd + Shift + R`**（Windows 按 **`Ctrl + Shift + R`**），人物立刻切换！

---

## 八、小朋友翻车急救手册（常见报错与一键修法）

| 遇到的现象 / 报错 | 是什么原因 | 一秒怎么修 |
| :--- | :--- | :--- |
| Windows 打包传到 Linux 服务器后运行报错 `'\r': command not found` 或 `bad interpreter` | Windows 记事本/解压带入了 `CRLF` 回车符 | 在 Linux 服务器里跑一行 `sed -i 's/\r$//' /root/work/scripts/*.sh && chmod +x /root/work/scripts/*.sh` 立刻解决 |
| `scp` 上传/下载报错 `unknown option -- p` 或连不上 | `ssh` 端口是小写 `-p`，而 **`scp` 端口必须是大写 `-P`** | 把 `scp -p 端口号` 改成 **`scp -P 端口号`** |
| 国内 GPU 服务器（AutoDL 等）下载 HuggingFace 模型极慢或超时 | 国内直连 HuggingFace 被限速 | 运行脚本前先敲一行 `export HF_ENDPOINT=https://hf-mirror.com`（若使用 AutoDL 也可敲 `source /etc/network_turbo` 开学术加速） |
| 普通 Linux GPU 服务器报错 `No space left on device` | 系统盘 `/` 空间满，没有放到大数据盘 | 先用 `df -h` 找到大硬盘目录（AutoDL 是 `/root/autodl-tmp`），把 `--work-dir` 改成 `/root/autodl-tmp/work` |
| `nvidia-smi: command not found` 或报错无 CUDA | 选成了纯 CPU 机器（Colab 忘了选 GPU） | 切换成 NVIDIA CUDA GPU 实例（推荐 A100 / RTX 4090 / L4） |
| 跑 `03_fit_gnm_v4.py` 屏幕几十秒不动，以为卡死 | CPU 逐张找 729 个五官点，每张约 30 秒，并不是卡死 | 耐心等 3～5 分钟看到 `orbit_00x: median sigma=...` 正常输出即可；若在 Colab 顶部一直卡“正在连接”，点「代码执行程序 → 重启会话」（别点删除运行时）再续跑 |
| 报错 `No module named 'ai_edge_litert'` | 缺少 Google GNM 依赖的 LiteRT 推理库 | 在服务器/Colab 敲 `pip install -q ai-edge-litert` 后重试 |
| 换完新人，浏览器打开还是旧人物 Clara 或戴着旧头发 | 浏览器缓存了旧静态文件，或没删旧角色的 `hair_meta.json` / `hair_groom.bin` | 先删除旧 `public/assets/hair_meta.json`、`hair_groom.bin`、`tex_hair_shell*.jpg`，再按 **`Cmd + Shift + R`**（Windows **`Ctrl + Shift + R`**）；还不行就把 `public/js/app.js` 里的 `?v=12` / `?v=14` 统一递增保存刷新 |
| 点 `Blink`（闭眼）或 `Smile`（笑）没反应或变丑 | 没生成 `expr_closed.jpg` / `expr_smile.jpg`，或生成时人物构图/机位偏移 | 固定机位基于 `00_front.jpg` 重新生成像素对齐的闭眼/露齿笑图并重跑 |
| 头顶头发还是模糊 | 漏掉了「45°～70° 俯拍头顶」的那 4～5 张 AI 多视角图 | 补生成 `08_top_front`～`12_top_zenith` 俯拍图放进文件夹重跑 |
| 侧脸发糊、没有皮肤毛孔纹理 | 旧版烘焙正脸权重（`180×`）压过了侧脸图，或法线增益偏弱 | 用最新版 `05_bake_uv_textures.py` 重烘；若本地已有对齐的 `mv_4k/cameras_mv.json`，直接跑 `scripts/07_local_polish_mv4k.py` 25 秒本地重烘即可 |
| 头发乱糟糟/毛刺多、发际线泛紫或领口有锯齿黑缝 | 3DGS 残留衣领高斯、外突漂浮针状点或 `SH-1` 色彩过冲 | 先点顶部 **`3DGS Hair`** 切 **`4K UV Hair`** 确认底图正常，然后跑一行 `scripts/07_local_polish_mv4k.py --skip_bake`（3 秒本地清洗，自动备份原文件） |
| `node server.mjs` 报错 `EADDRINUSE: address already in use 127.0.0.1:8080` | 本地服务本来就开着，不需要重复启动 | 直接去浏览器访问 `http://127.0.0.1:8080/`；想换端口 Mac 用 `PORT=3000 node server.mjs`，Windows 用 `$env:PORT=3000; node server.mjs` |
| 忘记给服务器/Colab 关机怎么办？ | 不关机就会按小时持续扣费 | Colab 去右上角下拉 →「管理会话」点「终止」；AutoDL/云服务器去网页控制台立刻点「关机 / 释放实例」 |
