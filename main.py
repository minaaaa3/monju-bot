import asyncio
import os
import re
import httpx
import pandas as pd
from dotenv import load_dotenv
from google import genai
from crawl4ai import AsyncWebCrawler
from schema import FAQDataset, QAItem

# .envファイルから環境変数を読み込む
load_dotenv()

# Gemini APIの設定
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    print("Error: GEMINI_API_KEY is not set in .env file")
    exit(1)

# 新しい SDK (google-genai) のクライアント作成
client = genai.Client(api_key=GEMINI_API_KEY)

async def is_url_accessible(url: str) -> bool:
    """URLがアクセス可能かチェックする"""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(url, follow_redirects=True)
            return response.status_code == 200
    except Exception:
        return False

async def validate_links_in_dataset(dataset: FAQDataset):
    """Q&Aセット内のURLを検証し、アクセス不能なものは置換または注釈を付ける"""
    if not dataset or not dataset.items:
        return

    url_pattern = r'https?://[^\s)\]]+'

    for item in dataset.items:
        # 回答文内のURLをチェック
        urls_in_answer = re.findall(url_pattern, item.answer)
        for url in urls_in_answer:
            if not await is_url_accessible(url):
                print(f"Warning: Inaccessible URL found in answer: {url}")
                # アクセス不能なURLをテキストに置き換える（または注釈を追加）
                item.answer = item.answer.replace(url, f"{url} (※現在アクセス制限またはリンク切れの可能性があります)")
                item.status = "要確認"
        
        # source_urlのチェック
        if not await is_url_accessible(item.source_url):
            print(f"Warning: Inaccessible source_url found: {item.source_url}")
            item.status = "要確認"

async def crawl_and_extract_faq(url: str):
    print(f"--- Processing: {url} ---")
    
    # 事前にURLの生存確認を行う
    if not await is_url_accessible(url):
        print(f"Skipping: Source URL is inaccessible: {url}")
        return None

    # Step 3: クロール
    async with AsyncWebCrawler() as crawler:
        result = await crawler.arun(url=url)

        if not result.success:
            print(f"Failed to crawl {url}: {result.error_message}")
            return None

        markdown_content = result.markdown
        print(f"Scraping successful. Extracting FAQs with Gemini...")

    # Step 3: LLMプロンプト
    prompt = f"""
あなたは非常に精密なデータ抽出アシスタントです。
提供されたWebページのテキストから、ユーザーの疑問を解決するQ&Aセットを網羅的に作成してください。

【最重要ルール: URLの正確性】
1. 回答やソースURLに含めるURLは、提供されたテキスト内に「一字一句違わずに」存在するもののみを使用してください。
2. 存在しないURLや、推測に基づくURL、不完全なURL（例: http://... で終わるもの）は絶対に含めないでください。
3. テキスト内にURLが見当たらない場合は、そのQ&Aの作成を控えるか、URLを含まない形で構成してください。
4. ページ内で「学内限定」や「学外からはアクセス不可」と明記されているリンクについては、その旨を回答に含めるか、リンクを省いてください。

提供されたテキスト:
---
{markdown_content}
---
"""

    # Step 3: 構造化出力 (Structured Output) with retry logic
    max_retries = 5
    # gemini-3.5-flashは通常Proより制限が緩いですが、安定のため待機時間を維持
    retry_delay = 65 

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash",
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": FAQDataset,
                },
            )

            faq_dataset = response.parsed

            # URLの検証を実行
            if faq_dataset:
                print("Validating extracted URLs...")
                await validate_links_in_dataset(faq_dataset)

            return faq_dataset

        except Exception as e:
            error_str = str(e)
            if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                if attempt < max_retries - 1:
                    print(f"Rate limit hit (429). Retrying in {retry_delay} seconds... (Attempt {attempt + 1}/{max_retries})")
                    await asyncio.sleep(retry_delay)
                    continue
                else:
                    print(f"Max retries reached for {url} due to rate limiting.")
            
            print(f"Failed to call Gemini API or parse response for {url}: {e}")
            return None

def save_to_csv(faq_items: list, filename="faq_output.csv"):

    if not faq_items:
        print("No data to save.")
        return

    # データを辞書のリストに変換
    data = [item.model_dump() for item in faq_items]
    df = pd.DataFrame(data)
    
    # モデルに含まれるstatus列を使用する
    df.to_csv(filename, index=False, encoding='utf-8-sig')
    print(f"\n[DONE] Successfully saved {len(data)} items to {filename}")

async def main():
    input_file = "input_urls.csv"
    
    # 入力用CSVが存在するか確認
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found. Please create it first.")
        # サンプルを作成
        with open(input_file, "w") as f:
            f.write("url\nhttps://www.med.niigata-u.ac.jp/pme/el/index.html")
        print(f"Created a sample {input_file}. Please add URLs and run again.")
        return

    # CSVからURLを読み込む
    try:
        urls_df = pd.read_csv(input_file)
        if 'url' not in urls_df.columns:
            print(f"Error: {input_file} must have a column named 'url'")
            return
        urls = urls_df['url'].dropna().tolist()
    except Exception as e:
        print(f"Error reading {input_file}: {e}")
        return

    print(f"Starting batch process for {len(urls)} URLs...")
    
    all_extracted_items = []
    
    for i, url in enumerate(urls):
        if i > 0:
            # 連続のリクエストによるレート制限を避けるため、少し待機
            await asyncio.sleep(2)
            
        faq_dataset = await crawl_and_extract_faq(url)
        if faq_dataset and faq_dataset.items:
            all_extracted_items.extend(faq_dataset.items)
            print(f"Extracted {len(faq_dataset.items)} items from {url}")
    
    # 最終的な結果をCSVに保存
    save_to_csv(all_extracted_items)

if __name__ == "__main__":
    asyncio.run(main())
