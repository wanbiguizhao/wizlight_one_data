# -*- coding: utf-8 -*-
# 用 Windows 自带 GDI+ 画 ds_cnn_v2 模型结构图（不依赖 matplotlib / 第三方库）。
# 用法：pwsh -File docs/draw_model_ds_cnn_v2.ps1
# 输出：docs/model_ds_cnn_v2.png（2 倍超采样，1720x1060 逻辑尺寸）
# 所有形状/MAC 数字均取自 pipeline/config.py 与 pipeline/models.py，改模型要同步这里。
#
# 注意：PowerShell 函数是动态作用域，子函数会看到调用者的局部变量。
# 所以缩放常量必须叫 $SCALE、文本参数必须叫 $text——叫 $S / $s 会被互相覆盖。

Add-Type -AssemblyName System.Drawing

$SCALE = 2
$BW = 1720
$BH = 1060
$GUnit = [System.Drawing.GraphicsUnit]::Pixel

$bmp = [System.Drawing.Bitmap]::new([int]($BW * $SCALE), [int]($BH * $SCALE))
$g   = [System.Drawing.Graphics]::FromImage($bmp)
$g.SmoothingMode     = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
$g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit

$FAMILY = 'Microsoft YaHei'
$C_INK  = '#1F2733'
$C_MUT  = '#6B7785'
$C_LINE = '#C3CBD6'
$C_ARK  = '#8A96A5'

function Col([string]$hex) { return [System.Drawing.ColorTranslator]::FromHtml($hex) }

function GetFont([double]$size, [bool]$bold) {
    $style = if ($bold) { [System.Drawing.FontStyle]::Bold } else { [System.Drawing.FontStyle]::Regular }
    return [System.Drawing.Font]::new($FAMILY, [single]($size * $SCALE), $style, $GUnit)
}

function Box([double]$x, [double]$y, [double]$w, [double]$h, [string]$fill, [string]$border, [double]$radius) {
    $p = [System.Drawing.Drawing2D.GraphicsPath]::new()
    $rx = [single]($x * $SCALE); $ry = [single]($y * $SCALE)
    $rw = [single]($w * $SCALE); $rh = [single]($h * $SCALE)
    if ($radius -le 0) {
        $p.AddRectangle([System.Drawing.RectangleF]::new($rx, $ry, $rw, $rh))
    } else {
        $d = [single]($radius * 2 * $SCALE)
        $p.AddArc($rx, $ry, $d, $d, 180, 90)
        $p.AddArc($rx + $rw - $d, $ry, $d, $d, 270, 90)
        $p.AddArc($rx + $rw - $d, $ry + $rh - $d, $d, $d, 0, 90)
        $p.AddArc($rx, $ry + $rh - $d, $d, $d, 90, 90)
        $p.CloseFigure()
    }
    if ($fill) {
        $b = [System.Drawing.SolidBrush]::new((Col $fill))
        $g.FillPath($b, $p); $b.Dispose()
    }
    if ($border) {
        $pen = [System.Drawing.Pen]::new((Col $border), [single](1.4 * $SCALE))
        $g.DrawPath($pen, $p); $pen.Dispose()
    }
}

function Txt([string]$text, [double]$x, [double]$y, [double]$size, [bool]$bold, [string]$color) {
    $f = GetFont $size $bold
    $b = [System.Drawing.SolidBrush]::new((Col $color))
    $g.DrawString($text, $f, $b, [single]($x * $SCALE), [single]($y * $SCALE))
    $f.Dispose(); $b.Dispose()
}

function TxtC([string]$text, [double]$x, [double]$w, [double]$y, [double]$size, [bool]$bold, [string]$color) {
    $f = GetFont $size $bold
    $b = [System.Drawing.SolidBrush]::new((Col $color))
    $sz = $g.MeasureString($text, $f)
    $dx = [single]([double]($x * $SCALE) + ([double]($w * $SCALE) - $sz.Width) / 2)
    $g.DrawString($text, $f, $b, $dx, [single]($y * $SCALE))
    $f.Dispose(); $b.Dispose()
}

function Line([double]$x1, [double]$y1, [double]$x2, [double]$y2, [string]$color) {
    $pen = [System.Drawing.Pen]::new((Col $color), [single](2.0 * $SCALE))
    $pen.EndCap = [System.Drawing.Drawing2D.LineCap]::Round
    $g.DrawLine($pen, [single]($x1 * $SCALE), [single]($y1 * $SCALE),
                      [single]($x2 * $SCALE), [single]($y2 * $SCALE))
    $pen.Dispose()
}

function Arrow([double]$x1, [double]$y1, [double]$x2, [double]$y2, [string]$color) {
    $pen = [System.Drawing.Pen]::new((Col $color), [single](2.0 * $SCALE))
    $pen.EndCap = [System.Drawing.Drawing2D.LineCap]::Round
    $g.DrawLine($pen, [single]($x1 * $SCALE), [single]($y1 * $SCALE),
                      [single]($x2 * $SCALE), [single]($y2 * $SCALE))
    $pen.Dispose()
    $ang = [Math]::Atan2(($y2 - $y1), ($x2 - $x1))
    $hl = 11.0; $hw = 5.5
    $ax = $x2 - $hl * [Math]::Cos($ang)
    $ay = $y2 - $hl * [Math]::Sin($ang)
    $pts = @(
        [System.Drawing.PointF]::new([single]($x2 * $SCALE), [single]($y2 * $SCALE)),
        [System.Drawing.PointF]::new([single](($ax + $hw * [Math]::Sin($ang)) * $SCALE),
                                     [single](($ay - $hw * [Math]::Cos($ang)) * $SCALE)),
        [System.Drawing.PointF]::new([single](($ax - $hw * [Math]::Sin($ang)) * $SCALE),
                                     [single](($ay + $hw * [Math]::Cos($ang)) * $SCALE))
    )
    $b = [System.Drawing.SolidBrush]::new((Col $color))
    $g.FillPolygon($b, [System.Drawing.PointF[]]$pts); $b.Dispose()
}

# ---------- 背景与标题 ----------
$g.Clear((Col '#FFFFFF'))
Txt 'WiZ 灯控语音多分类模型 · ds_cnn_v2' 40 34 30 $true $C_INK
Txt '共享 DS-CNN 骨干 + 房间 / 动作 / 参数三头分类 ｜ 输入 3.9 s 以内的整句指令，int8 后 42.6 KB，可跑在 ESP32-S3' 40 84 15 $false $C_MUT

# ---------- 主干一行 ----------
$rowY = 190
$rowH = 200

$boxes = @(
    @{ t='输入';     s1='Fbank 特征';              s2='[1, T, 40]';     s3='T = 32 帧桶对齐，≤ 576';
       x=40;   w=190; fill='#E8F1FB'; border='#2F6EB5' },
    @{ t='stem';     s1='Conv 3×3 /2 · BN · ReLU'; s2='24 × 195 × 20';  s3='264 参数 · 0.84 M MAC';
       x=270;  w=230; fill='#FFFFFF'; border='#C3CBD6' },
    @{ t='DS 块 1';  s1='dw3×3 /2 + pw1×1';        s2='48 × 98 × 10';   s3='1,512 参数 · 1.34 M MAC';
       x=530;  w=230; fill='#FFFFFF'; border='#C3CBD6' },
    @{ t='DS 块 2';  s1='dw3×3 /2 + pw1×1';        s2='64 × 49 × 5';    s3='3,728 参数 · 0.86 M MAC';
       x=790;  w=230; fill='#FFFFFF'; border='#C3CBD6' },
    @{ t='DS 块 3';  s1='dw3×3 /2,1 + pw1×1';      s2='96 × 25 × 5';    s3='7,040 参数 · 0.84 M MAC';
       x=1050; w=230; fill='#FFFFFF'; border='#C3CBD6' },
    @{ t='全局池化'; s1='mean + energy';           s2='96×25×5 → 192';  s3='0 参数 · 无乘加';
       x=1310; w=170; fill='#FDF3E3'; border='#D08A28' },
    @{ t='全连接';   s1='192 → 128 · ReLU';        s2='embedding 128';  s3='24,704 参数 · 0.02 M MAC';
       x=1510; w=170; fill='#EAF6EC'; border='#2E8B57' }
)

for ($i = 0; $i -lt $boxes.Count; $i++) {
    $b = $boxes[$i]
    Box $b.x $rowY $b.w $rowH $b.fill $b.border 14
    TxtC $b.t  $b.x $b.w ($rowY + 20) 19 $true  $C_INK
    TxtC $b.s1 $b.x $b.w ($rowY + 56) 13 $false $C_MUT
    TxtC $b.s2 $b.x $b.w ($rowY + 90) 15 $true  $C_INK
    TxtC $b.s3 $b.x $b.w ($rowY + 122) 12 $false $C_MUT
    if ($i -lt $boxes.Count - 1) {
        $nx = $boxes[$i + 1].x
        Arrow ($b.x + $b.w + 4) ($rowY + $rowH / 2) ($nx - 6) ($rowY + $rowH / 2) $C_ARK
    }
}

# ---------- 三分支头 ----------
# 走「汇流总线」而不是从全连接直接斜拉三根线：斜线会横穿头部的框和文字。
# 路径：全连接底部 -> 斜向左上到总线 -> 竖向总线 -> 每个头水平插入。
$busX = 1272
$headX = 1300
$headW = 380
$headH = 108
$heads = @(
    @{ t='房间头 · Linear 128→6'; s='5 个房间 + 无效类';              y=450 },
    @{ t='动作头 · Linear 128→5'; s='开 / 关 / 调亮 / 调暗 + 无效类';  y=590 },
    @{ t='参数头 · Linear 128→7'; s='亮度 / 色温 / 模式 + 无效类';    y=730 }
)

Line 1595 ($rowY + $rowH) $busX 420 '#A185BE'
Line $busX 420 $busX ($heads[-1].y + $headH / 2) '#A185BE'
foreach ($h in $heads) {
    $cy = $h.y + $headH / 2
    Arrow ($busX + 2) $cy ($headX - 6) $cy '#A185BE'
    Box $headX $h.y $headW $headH '#F4ECF8' '#8A5CB8' 14
    Txt $h.t ($headX + 22) ($h.y + 16) 16 $true $C_INK
    Txt $h.s ($headX + 22) ($h.y + 48) 14 $false $C_MUT
    Txt 'softmax → 置信度' ($headX + 22) ($h.y + 74) 12 $false '#9A8AAE'
}

# ---------- 预算 chips ----------
$chipW = 290
$chipH = 84
$chips = @(
    @{ big='39,570 参数';      sub='int8 权重 42.6 KB';       x=660; y=440 },
    @{ big='5.71 M MAC';      sub='满窗 576 帧';             x=970; y=440 },
    @{ big='2.39 M MAC';      sub='典型 237 帧 · 省 38.8%';  x=660; y=540 },
    @{ big='93,600 激活峰值'; sub='fp32 365.6 KB / int8 91.4 KB'; x=970; y=540 }
)
foreach ($c in $chips) {
    Box $c.x $c.y $chipW $chipH '#FFFFFF' $C_LINE 10
    Txt $c.big ($c.x + 18) ($c.y + 12) 18 $true '#1F2733'
    Txt $c.sub ($c.x + 18) ($c.y + 46) 12 $false $C_MUT
}

# ---------- 两个说明面板 ----------
$panX = 40
$panW = 590

Box $panX 440 $panW 190 '#F8FAFC' '#D6DEE8' 12
Txt '长度协议：训练 = 部署' ($panX + 20) 456 16 $true '#2F6EB5'
Txt '· 训练按 32 帧桶分组凑 batch，同批同 T' ($panX + 20) 492 13 $false $C_INK
Txt '· 推理 / 端侧补到同一桶，最多补 31 帧静音（非 0）' ($panX + 20) 522 13 $false $C_INK
Txt '· 池化是 mean+energy，对 T 敏感；协议错位掉 9 个点' ($panX + 20) 552 13 $false $C_INK
Txt '· VAD 3.9 s 强制断句，仍截断的句子一律拒识' ($panX + 20) 582 13 $false $C_INK

Box $panX 650 $panW 230 '#F8FAFC' '#D6DEE8' 12
Txt '结构化解码：零算力消掉非法组合' ($panX + 20) 666 16 $true '#8A5CB8'
Txt '· 动作定了之后，参数只在「合法集合 ∪ 无效」内 argmax' ($panX + 20) 702 13 $false $C_INK
Txt '· 置信度仍取原始 softmax，不做子集归一化，阈值刻度不变' ($panX + 20) 732 13 $false $C_INK
Txt '· 接受条件：三头都不是无效类，且三个 conf 均 ≥ 阈值' ($panX + 20) 762 13 $false $C_INK
Txt '· 「开灯带夜灯」「调亮度带色温」这类输出直接出局' ($panX + 20) 792 13 $false $C_INK
Txt '· 端侧 vc_bind_allowed 与训练侧 VALID_BIND 同源' ($panX + 20) 822 13 $false $C_INK

# ---------- 底部条 ----------
Box 40 900 1640 120 '#F3F6FA' '#D6DEE8' 12
Txt '部署链路' 62 918 15 $true $C_MUT
Txt 'PyTorch → TorchScript → pnnx → ncnn → int8 → ESP32-S3' 62 948 18 $true $C_INK
Txt 'pnnx 按 576 帧定长导出，ncnn 运行时按 h 重算，端侧只喂到桶的帧数' 62 982 12 $false $C_MUT

Txt '实测（test 可部署口径 1,677 条）' 1080 918 15 $true $C_MUT
Txt '三头全对 94.81% · 端到端 90.91%' 1080 948 18 $true '#2E8B57'
Txt '阈值 0.55 · 负样本误触发 0.00% · 平均 237 帧' 1080 982 12 $false $C_MUT

$out = Join-Path $PSScriptRoot 'model_ds_cnn_v2.png'
$bmp.Save($out, [System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose(); $bmp.Dispose()
"saved: $out"
