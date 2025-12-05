import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

## define diffusion forward core
class DiffusionForward:
    def __init__(self, T = 1000, beta_start = 0.00001, beta_end = 0.002):
        """
        Arg: 
            T: total diffusion step
            beta_start: beta_1
            beta_end: beta_end
        """
        self.T = T
        self.beta_start = beta_start
        self.beta_end = beta_end

        # linear increase kernel
        self.beta = np.linspace(beta_start, beta_end, T,dtype = np.float32)
        self.alpha = 1.0 - self.beta
        
        # get multi_alpha
        self.multi_alpha = np.cumprod(self.alpha, axis = 0) # shape:(T,)
        

    def q_sample(self, x0, t, noise=None):
        """
        Forward Function, from x0 to xt;
        x_t  =  sqrt(multi_alpha[t])* x0 + sqrt(1-multi_al) * noise
        """
        if t == 0:
            return x0.copy() # 不加噪

        if t >= self.T:
            t = self.T - 1

        alpha_t = 1.0 if t == 0 else self.alpha[t-1]

        if noise is None:
            noise = np.randn(*x0.shape).astype(np.float32)
        
        sqrt_alpha_mul = np.sqrt(alpha_t)
        sqrt_1_alpha_mul = np.sqrt(1-alpha_t)
        x_t = sqrt_alpha_mul * x0 + sqrt_1_alpha_mul * noise 
        
        x_t = np.clip(x_t, 0.0, 1.0)

        return x_t

def load_and_preprocess_image(path,target_size=(256,256)):
    """
    Args:
        load picture -> [0,1] float32
        target_size: [H,W]
    Returns:
        x0: shape (H,W,C)-> [0,1]
    """ 
    img = Image.open(path).convert("RGB") # turn to RGB
    img_np = np.array(img)
    print(f"原始图片（未缩放）形状: {img_np.shape}")
    img = img.resize(target_size, Image.Resampling.LANCZOS)
    # 把值归一化0-1
    x0 = np.array(img).astype(np.float32) / 255.0

    return x0

def postprocess_img(x_t):
    """
    turn [0,1] numpy to 0-255 unit8 graph type
    """
    return (x_t*255).astype(np.uint8)
        
def main():
    img_path = "./data/dog.png"
    T = 1000
    target_size = (256,256)
    TS = [0,100,500,999]

    diffusion =  DiffusionForward(T=T,beta_start = 0.0001, beta_end = 0.02)

    x0 = load_and_preprocess_image(img_path,target_size = target_size)
    print("original graph size is,",x0.shape)
    
    ## add noise for each t
    fixed_noise = np.random.randn(*x0.shape).astype(np.float32)
    x_s = []
    for t in TS:
        x_t = diffusion.q_sample(x0,t,noise=fixed_noise)
        x_s.append(postprocess_img(x_t))
    

    ## show noise graph
    plt.figure(figsize = (16,4))
    for i, (t, x_t) in enumerate(zip(TS,x_s)):
        plt.subplot(1,len(TS),i+1)
        plt.imshow(x_t)
        plt.title(f"t = {t}",fontsize = 16)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig("./result/diffusion_forward_noise.png",dpi=300, bbox_inches="tight")
    plt.show()

    for t, x_t in zip(TS, x_s):
        Image.fromarray(x_t).save(f"x_t_{t}.jpg")

if __name__ == "__main__":
    main()
    
