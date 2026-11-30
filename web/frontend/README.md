# CalliGen 前端

基于 React、TypeScript 和 Vite 的书法设计界面，包含 Sketch 画板、绘图工具栏和书法结果预览面板。

## 本地运行

```bash
cd web/frontend
npm ci
npm run dev
```

打开开发服务器输出的地址，并访问 `/calligen`，默认地址为 `http://localhost:5173/calligen`。开发代理把 `/api` 请求转到 `127.0.0.1:8000`，需要先从仓库根目录运行 `python3 scripts/start_demo.py` 启动模型后端。

## 构建与预览

```bash
npm run build
npm run preview
```

正式演示使用 `npm run build` 后由 FastAPI 同时提供前端和模型接口，统一访问 `http://localhost:8000/calligen`。通过 SSH 转发 8000 端口即可在自己的电脑访问，具体命令见仓库根目录 README。

风格从 `/api/styles` 加载，只显示实际可用模型；支持载入“永 / 水 / 书法”示例、手绘、生成预览及 PNG 下载。空白输入、不可用风格和服务错误会显示提示。`npm run preview` 仅用于查看静态构建；模型演示请使用上述 FastAPI 服务。
