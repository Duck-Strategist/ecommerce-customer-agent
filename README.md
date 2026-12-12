# ecommerce-customer-agent

电商智能客服 Agent 项目。

## 快速开始

本项目使用 [`uv`](https://docs.astral.sh/uv/) 进行 Python 版本、虚拟环境与依赖管理。

### 1. 同步环境与依赖

```bash
# 安装项目与开发依赖（会自动创建 .venv 并使用 .python-version 指定的 Python）
uv sync
```

常用 `uv` 命令：
- 添加运行依赖：`uv add <package>`
- 添加开发依赖：`uv add --dev <package>`
- 运行测试：`uv run pytest`
- 代码检查与格式化：`uv run ruff check .` / `uv run ruff format .`

### 2. 安装 Git Hooks

```bash
uv run pre-commit install --hook-type pre-commit --hook-type commit-msg
```

### 3. 环境变量配置

```bash
cp .env.example .env
# 按需填写 .env 中的配置项（.env 已被 .gitignore 忽略）
```

## 工程规范

详细分支策略（GitHub Flow）与提交规范（Conventional Commits）请参见 [CONTRIBUTING.md](./CONTRIBUTING.md)。
