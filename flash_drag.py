import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk

class FlashDragApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Flash-Drag Simulator")
        
        self.image_path = None
        self.original_img = None
        self.processed_img = None
        
        self.setup_ui()

    def setup_ui(self):
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Controls Frame
        ctrl_frame = ttk.Frame(main_frame)
        ctrl_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10)
        
        ttk.Button(ctrl_frame, text="Load Image", command=self.load_image).pack(fill=tk.X, pady=5)
        
        # Flash Weight
        ttk.Label(ctrl_frame, text="Flash Weight (0.0 - 1.0)").pack(anchor=tk.W, pady=(10, 0))
        self.flash_slider = ttk.Scale(ctrl_frame, from_=0.0, to=1.0, orient=tk.HORIZONTAL, command=self.update_preview)
        self.flash_slider.set(0.5)
        self.flash_slider.pack(fill=tk.X)
        
        # Drag Length
        ttk.Label(ctrl_frame, text="Drag Length").pack(anchor=tk.W, pady=(10, 0))
        self.length_slider = ttk.Scale(ctrl_frame, from_=0, to=500, orient=tk.HORIZONTAL, command=self.update_preview)
        self.length_slider.set(50)
        self.length_slider.pack(fill=tk.X)
        
        # Drag Angle
        ttk.Label(ctrl_frame, text="Drag Angle (deg)").pack(anchor=tk.W, pady=(10, 0))
        self.angle_slider = ttk.Scale(ctrl_frame, from_=0, to=360, orient=tk.HORIZONTAL, command=self.update_preview)
        self.angle_slider.set(45)
        self.angle_slider.pack(fill=tk.X)
        
        ttk.Button(ctrl_frame, text="Save Image", command=self.save_image).pack(fill=tk.X, pady=20)
        
        # Canvas for Preview
        self.canvas = tk.Canvas(main_frame, bg="gray")
        self.canvas.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    def load_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.tiff *.tif *.bmp")])
        if path:
            self.image_path = path
            full_res = cv2.imread(path)
            self.original_img = full_res
            
            # Create a downsampled version for fast preview
            h, w = full_res.shape[:2]
            self.preview_img = full_res
            if max(h, w) > 1000:
                scale = 1000 / max(h, w)
                self.preview_img = cv2.resize(full_res, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                
            self.update_preview()

    def create_motion_blur_kernel(self, length, angle):
        if length <= 1:
            return np.array([[1.0]])
            
        # Convert angle to radians
        angle_rad = np.deg2rad(angle)
        
        # Create a kernel based on the line length and angle
        # The kernel size needs to be large enough to hold the line from origin to end
        kernel_size = int(length) + 1
        kernel = np.zeros((kernel_size, kernel_size))
        
        # We want the blur to go from the original position in one direction
        # To avoid shifting the image, we anchor the line at the 'center' 
        # but we only draw from center forward to length.
        # However, in a filter2D kernel, the anchor is the center of the kernel.
        # To keep the image from shifting, the line must be centered or the kernel
        # must be offset. The most stable way to simulate a "drag" from the start
        # position is to have the line start at the center and extend in one direction.
        
        center = kernel_size // 2
        dx = np.cos(angle_rad)
        dy = np.sin(angle_rad)
        
        for i in range(int(length)):
            x = int(center + i * dx)
            y = int(center + i * dy)
            if 0 <= x < kernel_size and 0 <= y < kernel_size:
                kernel[y, x] = 1.0
        
        # Normalize the kernel
        kernel /= kernel.sum()
        return kernel

    def apply_flash_drag(self, img=None):
        if img is None:
            img = self.original_img if self.original_img is not None else None
        if img is None:
            return None
            
        flash_weight = self.flash_slider.get()
        drag_weight = 1.0 - flash_weight
        length = int(self.length_slider.get())
        angle = self.angle_slider.get()
        
        # 1. Frozen Layer: Original * Flash Weight
        frozen = img.astype(np.float32) * flash_weight
        
        # 2. Dragged Layer: Motion Blur * Drag Weight
        kernel = self.create_motion_blur_kernel(length, angle)
        dragged = cv2.filter2D(img.astype(np.float32), -1, kernel) * drag_weight
        
        # Combined = (Original * w1) + (Blurred * w2)
        # This ensures the total brightness is conserved (sum of weights = 1)
        result = cv2.add(frozen, dragged)
        
        # Clip and convert back to uint8
        result = np.clip(result, 0, 255).astype(np.uint8)
        return result

    def update_preview(self, *args):
        if self.preview_img is None:
            return
            
        # Use the low-res preview image for real-time updates
        self.processed_preview = self.apply_flash_drag(self.preview_img)
        
        # Convert BGR to RGB for Pillow
        img_rgb = cv2.cvtColor(self.processed_preview, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        
        # Resize for preview while maintaining aspect ratio
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        if canvas_w < 10: canvas_w = 800 
        if canvas_h < 10: canvas_h = 600
        
        img_pil.thumbnail((canvas_w, canvas_h), Image.Resampling.LANCZOS)
        self.tk_img = ImageTk.PhotoImage(img_pil)
        
        self.canvas.delete("all")
        self.canvas.create_image(canvas_w//2, canvas_h//2, image=self.tk_img, anchor=tk.CENTER)

    def save_image(self):
        if self.original_img is None:
            return
        
        # Process the full-resolution image only when saving
        self.processed_img = self.apply_flash_drag(self.original_img)
        
        path = filedialog.asksaveasfilename(defaultextension=".jpg", 
                                            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png"), ("TIFF", "*.tiff")])
        if path:
            cv2.imwrite(path, self.processed_img)

if __name__ == "__main__":
    root = tk.Tk()
    app = FlashDragApp(root)
    root.geometry("1100x700")
    root.mainloop()
