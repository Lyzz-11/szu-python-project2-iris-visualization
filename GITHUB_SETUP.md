# GitHub 提交步骤

本项目需要提交一个可访问的 GitHub 仓库，仓库中应包含源码、依赖清单、数据、README 和实验报告。

## 1. 安装 Git

如果电脑还没有 Git，先安装：<https://git-scm.com/download/win>。

## 2. 在项目目录初始化仓库

在 `project2-visualization-student` 目录中打开终端：

```bash
git init
git add .
git commit -m "feat: complete Project 2 classifier visualization"
git branch -M main
```

如果已经配置过 Git 用户名和邮箱，直接执行上面的命令即可。否则先执行：

```bash
git config --global user.name "Yunzhou Li"
git config --global user.email "2025681110@users.noreply.github.com"
```

## 3. 创建 GitHub 仓库

1. 登录 GitHub，点击 **New repository**。
2. 仓库名建议：`szu-python-project2-iris-visualization`。
3. 选择 **Public**，或选择 Private 后在 Settings → Collaborators 中把助教和老师加入。
4. 不要勾选 “Add a README file”，因为本地已经有 README。

## 4. 关联远程仓库并推送

把下面的 `<你的用户名>` 和 `<仓库名>` 替换成实际值：

```bash
git remote add origin https://github.com/<你的用户名>/<仓库名>.git
git push -u origin main
```

推送成功后，把仓库地址填到：

- `README.md` 的“提交信息”一节；
- 实验报告中的 GitHub 地址一行。

## 5. 检查权限

退出自己的 GitHub 账号，或用无痕窗口打开仓库地址，确认：

- 仓库可以访问；
- README 能正常显示；
- `outputs/` 中的 8 张图存在；
- `Project2_Report_李云舟.pdf` 可以下载。

如果使用 Private 仓库，必须在 Settings → Collaborators 中添加助教和老师，否则无法批改。
