# ecommerce-customer-agent

电商智能客服 Agent 项目。

## 快速开始

### 1. 环境准备

建议使用 Python 3.11+ 与虚拟环境：

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -e ".[dev]"
```

### 2. 安装 Git Hooks

```bash
pre-commit install --hook-type pre-commit --hook-type commit-msg
```

### 3. 环境变量配置

```bash
cp .env.example .env
# 按需填写 .env 中的配置项（.env 已被 .gitignore 忽略）
```

## 工程规范

详细分支策略（GitHub Flow）与提交规范（Conventional Commits）请参见 [CONTRIBUTING.md](./CONTRIBUTING.md)。
