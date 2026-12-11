# 安全策略 · Security policy

## 报告漏洞

请不要在公开 Issue 里写漏洞细节，用 [GitHub 私下报告漏洞](https://github.com/Kukutx/llm-lab/security/advisories/new)（Security → Report a vulnerability）。请写清测试的提交、复现步骤和影响，例如某个评测集或配置文件能让命令行执行意外的操作、读写工作目录以外的文件，或泄露模型服务的接口密钥或 Hugging Face 令牌。

这是个人维护的项目，会尽快确认和修复，但不承诺固定的响应时间。只维护 `main` 分支的最新代码。

## Reporting a vulnerability

Please do not post vulnerability details in a public issue. Use [GitHub's private vulnerability reporting](https://github.com/Kukutx/llm-lab/security/advisories/new) (Security → Report a vulnerability). Include the commit you tested, the steps to reproduce and the impact, for example an eval set or config file that makes the CLI do something unexpected, read or write outside the working directory, or leak the model server API key or a Hugging Face token.

This is a personally maintained project. Reports are acknowledged as soon as possible, without a guaranteed response time. Only the latest code on `main` is maintained.
