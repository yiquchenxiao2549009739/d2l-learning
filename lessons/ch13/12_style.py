"""13.12 固定 VGG，训练对象换成图像像素。"""
from lab import run, panels, picture, foot
from data import sample, weights, NORMAL, as_image
from torchvision.models.vgg import make_layers, cfgs
from torchvision.transforms.functional import to_tensor
from PIL import Image
import torch
from torch.nn.functional import mse_loss


def gram(f):
    c, h, w = f.shape[1:]
    z = f.reshape(c, h*w)
    return (z @ z.T) / (c*h*w)


def features(net, image):
    z = NORMAL(image)
    styles = []
    for i, layer in enumerate(net):
        z = layer(z)
        if i in (1, 6, 11, 18):
            styles.append(gram(z))
    return z, styles


def experiment(style, device):
    net = make_layers(cfgs["D"])[:21]
    raw = weights("vgg16")
    net.load_state_dict({k:raw["features."+k] for k in net.state_dict()})
    del raw
    net.to(device).eval().requires_grad_(False)
    def read(name):
        img = sample(name).resize((224, 160), Image.Resampling.LANCZOS)
        return to_tensor(img)[None].to(device)
    content, reference = read("rainier.jpg"), read("autumn-oak.jpg")
    target, _ = features(net, content)
    _, grams = features(net, reference)
    image = content.clone().requires_grad_()
    optimizer = torch.optim.Adam([image], lr=.03)
    history = []
    for step in range(81):
        code, current = features(net, image)
        structure = mse_loss(code, target)
        texture = sum(mse_loss(a,b) for a,b in zip(current, grams))
        tv = (image.diff(dim=2).abs().mean() + image.diff(dim=3).abs().mean()) / 2
        loss = structure + style * 100 * texture + 2 * tv
        if step % 10 == 0:
            history.append([step, float(structure.detach()), float(texture.detach()), float(tv.detach()), float(loss.detach())])
        if step == 80:
            break
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            image.clamp_(0, 1)
    assert not any(p.grad is not None for p in net.parameters())
    fig,axes = panels("风格迁移   /   把图像像素交给优化器", columns=2, rows=2, gap=.04,
                      bottom=.115, top=.815)
    for ax,t,label in zip(axes[:3], [content,reference,image], ["内容  ·  山景","风格  ·  秋色","合成  ·  第 80 步"]):
        picture(ax, as_image(t[0]), label)
        ax.title.set_fontsize(11)
    a = axes[3]
    a.set_position([.56,.17,.345,.235])
    a.plot([r[0] for r in history],[r[2] for r in history],"o-",color="#00786e",ms=4)
    a.set_title("风格差异随更新步数变化",fontsize=11)
    a.set_xticks([0,40,80])
    a.tick_params(labelsize=9)
    a.grid(alpha=.2)
    foot(fig, f"风格系数 {style*100}    ·    只更新一张 160 × 224 的图，网络参数保持不变")
    return fig, dict(trace_fields=["step","content","style","tv","total"], trace=history,
                     weight=style*100), f"风格损失由 {history[0][2]:.5f} 变为 {history[-1][2]:.5f}，只更新像素。"


if __name__ == "__main__":
    run(12, "风格迁移的优化器实际在更新谁？", "style", [100,0], experiment, "风格相对强度，100 为默认")
