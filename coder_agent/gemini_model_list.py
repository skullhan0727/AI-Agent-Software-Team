import google.generativeai as genai
import os


try:
    # 請確保你的 API 金鑰已設定為環境變數
    genai.configure(api_key=os.environ["GEMINI_API_KEY"])

    print("可用的模型列表：")
    for m in genai.list_models():
        # 檢查模型是否支援 'generateContent' 方法
        if "generateContent" in m.supported_generation_methods:
            print(f"- 模型名稱: {m.name}")
            print(f"  顯示名稱: {m.display_name}")
            print(f"  支援的方法: {m.supported_generation_methods}\n")

except Exception as e:
    print(f"發生錯誤: {e}")

import os
import dotenv

# 獲取 .env 文件的路徑
dotenv_path = dotenv.find_dotenv()
print(f"找到的 .env 文件路徑: {dotenv_path}")

# 加載 .env 文件中的環境變數
result = dotenv.load_dotenv(dotenv_path)
print(f"加載結果: {'成功' if result else '失敗'}")

# 檢查特定的環境變數
api_key = os.environ.get("OPENAI_API_KEY")
if api_key:
    # 為安全起見，只顯示部分 API key
    masked_key = (
        api_key[:4] + "*" * (len(api_key) - 8) + api_key[-4:]
        if len(api_key) > 8
        else "****"
    )
    print(f"OPENAI_API_KEY: {masked_key}")
else:
    print("OPENAI_API_KEY 未設置")
