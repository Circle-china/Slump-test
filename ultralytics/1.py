import cv2
import numpy as np
import os


class ConcreteImageEnhancer:
    def __init__(self):
        # 阴影消除与增强参数（可按需微调）
        self.clahe_clip_limit = 2.5  # CLAHE对比度限制（值越大增强越激进）
        self.tile_grid_size = (8, 8)  # CLAHE分块大小（影响局部增强粒度）
        self.morph_kernel = np.ones((3, 3), np.uint8)  # 形态学核（消除阴影残留）
        self.gamma = 0.8  # Gamma校正值（<1提亮，>1压暗）

    def enhance_image(self, image):
        """
        核心增强流程（对所有图像执行）：
        1. YCrCb颜色空间分离亮度通道
        2. CLAHE增强局部对比度（抑制阴影）
        3. 形态学闭运算优化亮度过渡
        4. Gamma校正增强整体纹理
        """
        # 1. 分离YCrCb通道
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        y_channel, cr, cb = cv2.split(ycrcb)

        # 2. CLAHE增强亮度通道
        clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=self.tile_grid_size
        )
        y_enhanced = clahe.apply(y_channel)

        # 3. 形态学闭运算（消除阴影残留的暗斑）
        y_processed = cv2.morphologyEx(
            y_enhanced,
            cv2.MORPH_CLOSE,
            self.morph_kernel,
            iterations=1
        )

        # 4. 合并通道并转回BGR
        ycrcb_enhanced = cv2.merge([y_processed, cr, cb])
        enhanced_bgr = cv2.cvtColor(ycrcb_enhanced, cv2.COLOR_YCrCb2BGR)

        # 5. Gamma校正（提升混凝土纹理清晰度）
        enhanced_bgr = self.adjust_gamma(enhanced_bgr, self.gamma)

        # 6. 限制像素范围（避免过曝/伪影）
        return np.clip(enhanced_bgr, 0, 255).astype(np.uint8)

    def adjust_gamma(self, image, gamma=1.0):
        """Gamma校正工具函数"""
        inv_gamma = 1.0 / gamma
        gamma_table = np.array([
            ((i / 255.0) ** inv_gamma) * 255
            for i in np.arange(0, 256)
        ]).astype("uint8")
        return cv2.LUT(image, gamma_table)

    def process_single_image(self, input_path, output_path):
        """处理单张图像：读取→增强→保存"""
        image = cv2.imread(input_path)
        if image is None:
            print(f"警告：无法读取图像 {os.path.basename(input_path)}")
            return False

        # 强制执行增强
        enhanced_image = self.enhance_image(image)
        cv2.imwrite(output_path, enhanced_image)
        print(f"已增强：{os.path.basename(input_path)}")
        return True

    def batch_process(self, input_dir, output_dir):
        """批量处理文件夹内的所有图像"""
        os.makedirs(output_dir, exist_ok=True)
        supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')

        for filename in os.listdir(input_dir):
            if filename.lower().endswith(supported_formats):
                input_path = os.path.join(input_dir, filename)
                output_path = os.path.join(output_dir, filename)
                self.process_single_image(input_path, output_path)

        print("\n=== 批量处理完成 ===")
        print(f"输入文件夹：{input_dir}")
        print(f"输出文件夹：{output_dir}")


# ---------------------- 运行示例 ----------------------
if __name__ == "__main__":
    # 1. 初始化增强器（可调整参数，例如增大clipLimit让增强更明显）
    enhancer = ConcreteImageEnhancer()

    # 2. 配置路径（替换为实际文件夹）
    INPUT_FOLDER = r"D:\Program\paper\ultralytics-main\hunningtu\data\newdata\pics"  # 原始混凝土图像文件夹
    OUTPUT_FOLDER = r"D:\Program\paper\ultralytics-main\hunningtu\data\deal_pics\over"  # 增强后图像保存文件夹

    # 3. 执行批量增强
    enhancer.batch_process(INPUT_FOLDER, OUTPUT_FOLDER)