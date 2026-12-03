"""Top-down drawings of oracle reaches (no OpenGL needed): demo GIF + path overview PNG."""
import numpy as np
from PIL import Image, ImageDraw
from ezarm import Reacher2DEnv, IKOracle

S, SC = 360, 800  # canvas px, px per metre
def px(xy): return (S / 2 + SC * xy[0], S / 2 - SC * xy[1])

def draw(env, path, d=None):
    img = Image.new("RGB", (S, S), "white"); d = ImageDraw.Draw(img)
    for r in (env.r_min, env.r_max):
        d.ellipse([S/2 - SC*r, S/2 - SC*r, S/2 + SC*r, S/2 + SC*r], outline=(210, 210, 210))
    if len(path) > 1: d.line([px(p) for p in path], fill=(230, 120, 120), width=2)
    xp = env.data.xpos
    j0, j1, tip = xp[1, :2], xp[2, :2], env.fingertip
    d.line([px(j0), px(j1)], fill=(50, 100, 200), width=8)
    d.line([px(j1), px(tip)], fill=(50, 150, 100), width=8)
    t = px(env.target); d.ellipse([t[0]-8, t[1]-8, t[0]+8, t[1]+8], outline=(220, 170, 0), width=3)
    return img

env, frames = Reacher2DEnv(), []
oracle = IKOracle(env)
for ep in range(6):
    obs, info = env.reset(seed=100 + ep); path, done = [env.fingertip], False
    while not done:
        obs, _, term, trunc, info = env.step(oracle.act(obs)); path.append(env.fingertip)
        frames.append(draw(env, path)); done = term or trunc
    frames += [frames[-1]] * 15
frames[0].save("oracle_reaches.gif", save_all=True, append_images=frames[1:], duration=40, loop=0)

# overview: 60 reaches from random starts
img = Image.new("RGB", (S, S), "white"); d = ImageDraw.Draw(img)
for r in (env.r_min, env.r_max):
    d.ellipse([S/2 - SC*r, S/2 - SC*r, S/2 + SC*r, S/2 + SC*r], outline=(200, 200, 200))
for ep in range(60):
    env.reset(seed=1000 + ep); path, done = [env.fingertip], False
    while not done:
        _, _, term, trunc, info = env.step(oracle.act()); path.append(env.fingertip); done = term or trunc
    d.line([px(p) for p in path], fill=(120, 140, 220) if info["success"] else (220, 0, 0), width=1)
    t = px(env.target); d.ellipse([t[0]-3, t[1]-3, t[0]+3, t[1]+3], fill=(220, 170, 0))
img.save("oracle_paths.png")
print(len(frames), "frames")
