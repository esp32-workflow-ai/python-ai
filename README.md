# 食用须知

## 启用此python ai服务时，需要确保你的计算机/docker等已配置好了以下环境变量
#
### 各自官网都会说api的处理网站，某些没有网站的说明不支持
AI_BASE_URL=https://open.bigmodel.cn/api/paas/v4/
### api key密钥，注意保管 
### 这里用的是智谱注册白嫖：https://bigmodel.cn/apikey/platform
AI_API_KEY=xxxxxxxxxxxxxxxxxxxxxx

### ai模型类型，类型可以去各自ai官网查阅
AI_MODEL=GLM-4.5-Air

### 规范提供者 (openai即可)
AI_MODEL_PROVIDER=openai

### TAVILY google联网能力 api key
TAVILY_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxx

### yudao后端接口地址
YUDAO_BASE_URL=http://100.64.0.2:48080/app-api

### yudao后端application设置的密钥，避免随意滥用
AI_INTERNAL_SECRET=vFYnmTovQFO2gHAv1HznWIfTF79oQE3p

### 租户ID 默认就是1
YUDAO_TENANT_ID=1