DELIVER_LONG = 1600 # 交付图统一长边：跨图只有同尺寸才能逐像素比指标
COLOR_GAMMA = 1.6
REF_LONG = 618 # sigma 标定基准：长边为 618 px 时 radius 就等于像素 sigma

# 白场：分块分位数拟合成平滑白场再相除，用来压住横穿整页的阴影梯度（全局 p80 做不到）
LOCAL_WHITE_BLOCKS = 16
LOCAL_WHITE_Q = 90.0
# 压黑：gamma 保证 255→255，只压中间调，纸不会像线性拉伸那样发灰
CONTRAST_GAMMA = 1.3
# 锐度：上采样后的边缘补偿，手机扫描的"硬"观感主要来自这一步
SHARP_SIGMA = 1.0
SHARP_AMOUNT = 0.9

P3_SCALE, EDGE_BLUR, EDGE_P99 = 800, 9, 99.0

EDGE_BIN = 0.8
HOUGH_THR = 40
SEG_MIN_LEN = 0.35
SEG_MAX_GAP = 0.02
CLUSTER_D_THETA = 8.0
CLUSTER_D_RHO = 18.0

MIN_CROSS_ANGLE = 45.0
CAND_MARGIN = 0.02

PAGE_AREA_MIN = 0.15
PAGE_AREA_MAX = 0.90
PAGE_ANGLE_MIN = 50.0
PAGE_ANGLE_MAX = 130.0
SIDE_TOL_DEG = 3.0
SIDE_TOL_RHO = 8.0
SIDE_COV_MIN = 0.25
