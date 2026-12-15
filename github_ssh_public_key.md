# 本机 GitHub SSH 公钥

当前配置属于本机的 `root` 用户。

## 添加到 GitHub

打开 https://github.com/settings/ssh/new，类型选择 **Authentication Key**，粘贴以下完整公钥：

```text
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICz3UOz5nopzaId//uiv8JCGirgr+6ZcyikU8vnAMI6a github-di-20260514001120-gl5th
```

- 公钥文件：`/root/.ssh/id_ed25519_github.pub`
- 公钥指纹：`SHA256:Lf7vZ0dySgyhhI+OghDaMEmNFD75ezX4NxB3wiH5ikU`
- 私钥保存在：`/root/.ssh/id_ed25519_github`；本文件不包含私钥。

添加公钥后验证：

```bash
ssh -T git@github.com
```
