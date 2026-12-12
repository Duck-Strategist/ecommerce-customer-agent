# 贡献与 Git 协作规范 (Contributing Guide)

本项目采用 **GitHub Flow** 分支模型与 **Conventional Commits** 提交规范。

## 1. 分支管理策略 (GitHub Flow)

- **`main`**：主干分支，始终保持可部署、可运行状态，禁止直接向 `main` 推送未经评审的代码。
- **特性/修复分支**：从 `main` 拉取新分支进行开发，命名格式：
  - `feat/<short-description>`：新功能（例：`feat/order-refund-tool`）
  - `fix/<short-description>`：问题修复（例：`fix/intent-timeout`）
  - `docs/<short-description>`：文档更新
  - `refactor/<short-description>`：代码重构
  - `chore/<short-description>`：工程配置与依赖维护

### 标准开发流程

```bash
# 1. 同步主干并创建分支
git checkout main
git pull origin main
git checkout -b feat/your-feature

# 2. 开发与提交（遵循 Conventional Commits）
git add <files>
git commit -m "feat(agent): add order query tool"

# 3. 推送分支并在 GitHub 发起 Pull Request 至 main
git push -u origin feat/your-feature
```

## 2. 提交信息规范 (Conventional Commits)

格式：`<type>(<scope>): <subject>`

常用 `type`：
- `feat`: 新功能
- `fix`: Bug 修复
- `docs`: 文档变更
- `style`: 代码格式调整（不影响逻辑）
- `refactor`: 重构（既非新功能也非修复）
- `perf`: 性能优化
- `test`: 测试相关
- `build`: 构建或依赖变更
- `ci`: CI/CD 配置变更
- `chore`: 其他日常维护

项目已配置本地 commit 模板（`.gitmessage`）以及 `commitizen` `commit-msg` hook（需运行 `uv run pre-commit install --hook-type pre-commit --hook-type commit-msg` 激活）。

## 3. 代码质量检查

提交前 `pre-commit` 会自动执行以下检查（也可通过 `uv run` 手动执行）：
- 基础格式与安全：行尾空格、文件末尾换行、YAML/TOML/JSON 校验、大文件拦截、私钥检测
- Python 代码检查与格式化：`uv run ruff check .` 与 `uv run ruff format .`
- 单元测试：`uv run pytest`
- 提交信息校验：`commitizen`
