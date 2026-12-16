[app]
title = ABHI Studio FR Legends 3D
package.name = frlegends3d
package.domain = com.abhistudio.drift
source.dir = .
source.include_exts = py,png,jpg,npz,glb,txt,glsl
source.exclude_dirs = __pycache__,.git,.venv,bin,p4a-recipes
version = 1.0.0
requirements = python3==3.12.8,hostpython3==3.12.8,pygame,sdl2,sdl2_image,sdl2_mixer,sdl2_ttf,numpy,pyopengl
p4a.bootstrap = sdl2
p4a.local_recipes = ./p4a-recipes
orientation = landscape
fullscreen = 1
android.permissions = INTERNET,ACCESS_NETWORK_STATE,ACCESS_WIFI_STATE
android.api = 34
android.minapi = 24
android.ndk_api = 24
android.ndk = 28c
android.archs = arm64-v8a
android.accept_sdk_license = True
android.opengl_api = 2

[buildozer]
log_level = 2
warn_on_root = 1
