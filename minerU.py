import os
import time
import requests
import argparse
import logging
import datetime
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

try:
    import pypdf
    PDF_LIB = 'pypdf'
except ImportError:
    try:
        import PyPDF2
        PDF_LIB = 'PyPDF2'
    except ImportError:
        PDF_LIB = None

# 尝试加载.env文件
from pathlib import Path
env_file = Path('.env')
if env_file.exists():
    with open(env_file) as f:
        for line in f:
            if line.strip() and not line.startswith('#'):
                key, value = line.strip().split('=', 1)
                os.environ[key] = value

# --- 配置日志 ---
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')

# --- API 配置 ---
# 从环境变量中获取配置
API_BASE_URL = os.getenv('API_BASE_URL', 'https://api.302.ai')
API_KEY = os.getenv('API_KEY')
if not API_KEY:
    raise ValueError("环境变量 API_KEY 未设置，请设置环境变量 API_KEY")

# API端点
UPLOAD_URL = 'https://dash-api.302.ai/gpt/api/upload/gpt/image'
CREATE_TASK_URL = f'{API_BASE_URL}/302/v2/mineru/task'
QUERY_TASK_URL = f'{API_BASE_URL}/302/v2/mineru/task'
POLLING_INTERVAL = 5  # 轮询任务状态的间隔时间（秒）
QUERY_TIMEOUT = 120  # 查询超时时间（秒）
MAX_RETRIES = 3  # 最大重试次数
RETRY_BACKOFF = 2  # 重试退避倍数

# 上传请求头（无鉴权）
UPLOAD_HEADERS = {
    'accept': '*/*',
    'accept-language': 'zh-CN,zh;q=0.9,en;q=0.8,en-GB;q=0.7,en-US;q=0.6',
    'origin': 'https://xingcheng-chat.302.ai',
    'referer': 'https://xingcheng-chat.302.ai/',
    'sec-ch-ua': '"Not;A=Brand";v="99", "Microsoft Edge";v="139", "Chromium";v="139"',
    'sec-ch-ua-mobile': '?0',
    'sec-ch-ua-platform': '"Windows"',
    'sec-fetch-dest': 'empty',
    'sec-fetch-mode': 'cors',
    'sec-fetch-site': 'same-site',
    'user-agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/139.0.0.0 Safari/537.36 Edg/139.0.0.0',
}

# 解析任务相关请求头（需要鉴权）
TASK_HEADERS = {
    'Authorization': f'Bearer {API_KEY}',
    'Content-Type': 'application/json',
    'Accept': 'application/json'
}


def get_pdf_page_count(file_path: str) -> int:
    """
    使用本地PDF解析库读取PDF文件的页数
    
    Args:
        file_path (str): PDF文件路径
        
    Returns:
        int: 页数，如果读取失败返回0
    """
    if PDF_LIB is None:
        logging.warning("未安装PDF解析库(pypdf或PyPDF2)，无法本地读取页数")
        return 0
        
    try:
        if PDF_LIB == 'pypdf':
            with open(file_path, 'rb') as f:
                reader = pypdf.PdfReader(f)
                return len(reader.pages)
        elif PDF_LIB == 'PyPDF2':
            with open(file_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                return len(reader.pages)
    except Exception as e:
        logging.warning(f"读取PDF页数失败: {file_path}, 错误: {e}")
        
    return 0


def process_single_file(file_path: str, output_dir: str) -> dict:
    """
    处理单个文件的完整流程：上传、创建解析任务、轮询结果、下载文件。

    Args:
        file_path (str): 本地PDF文件的完整路径。
        output_dir (str): 保存结果的本地文件夹。

    Returns:
        dict: 一个包含处理结果的字典, e.g., 
              {'status': 'success', 'message': '...', 'page_count': 10}
    """
    filename = os.path.basename(file_path)
    base_result = {'status': 'failure', 'message': '', 'page_count': 0}

    # 首先读取本地PDF页数
    local_page_count = get_pdf_page_count(file_path)
    if local_page_count > 0:
        logging.info(f"本地读取PDF页数: {filename} 共 {local_page_count} 页")

    try:
        # --- 步骤 1: 上传文件获取URL（带重试机制）---
        logging.info(f"开始上传文件: {filename}")
        upload_retry_count = 0
        upload_backoff_time = 2
        pdf_url = None
        
        while upload_retry_count <= MAX_RETRIES:
            try:
                with open(file_path, 'rb') as f:
                    files = {'file': (filename, f, 'application/pdf')}
                    response = requests.post(
                        UPLOAD_URL, headers=UPLOAD_HEADERS, files=files, timeout=60)
                    response.raise_for_status()

                upload_result = response.json()
                logging.info(f"文件 '{filename}' 上传成功，服务器响应: {upload_result}")

                # 从上传响应中获取文件URL
                if upload_result.get('code') != 0:
                    base_result['message'] = f"上传失败 for {filename}: {upload_result.get('msg', '未知错误')}"
                    return base_result

                pdf_url = upload_result.get('data', {}).get('url')
                if not pdf_url:
                    base_result['message'] = f"无法从上传响应中获取文件URL for {filename}"
                    return base_result

                logging.info(f"获取到文件URL: {pdf_url} for {filename}")
                break
                
            except requests.exceptions.RequestException as e:
                upload_retry_count += 1
                if upload_retry_count > MAX_RETRIES:
                    base_result['message'] = f"上传失败，重试{MAX_RETRIES}次后放弃 for {filename}: {e}"
                    return base_result
                
                logging.warning(f"上传网络错误，{upload_backoff_time}秒后重试({upload_retry_count}/{MAX_RETRIES}) for {filename}: {e}")
                time.sleep(upload_backoff_time)
                upload_backoff_time *= RETRY_BACKOFF

        # --- 步骤 2: 创建PDF解析任务（带重试机制）---
        logging.info(f"开始创建解析任务: {filename}")
        create_task_payload = {
            'pdf_url': pdf_url,
            'parse_method': 'auto'
        }
        
        create_task_retry_count = 0
        create_task_backoff_time = 2
        task_id = None
        
        while create_task_retry_count <= MAX_RETRIES:
            try:
                response = requests.post(
                    CREATE_TASK_URL, 
                    headers=TASK_HEADERS, 
                    json=create_task_payload, 
                    timeout=300
                )
                response.raise_for_status()
                
                create_result = response.json()
                logging.info(f"创建解析任务成功: {create_result}")

                task_id = create_result.get('task_id')
                if not task_id:
                    base_result['message'] = f"无法从创建任务响应中获取 Task ID for {filename}"
                    return base_result

                logging.info(f"获取到 Task ID: {task_id} for {filename}")
                break
                
            except requests.exceptions.RequestException as e:
                create_task_retry_count += 1
                if create_task_retry_count > MAX_RETRIES:
                    base_result['message'] = f"创建任务失败，重试{MAX_RETRIES}次后放弃 for {filename}: {e}"
                    return base_result
                
                logging.warning(f"创建任务网络错误，{create_task_backoff_time}秒后重试({create_task_retry_count}/{MAX_RETRIES}) for {filename}: {e}")
                time.sleep(create_task_backoff_time)
                create_task_backoff_time *= RETRY_BACKOFF

        # 等待服务端开始处理任务
        logging.info(f"等待 {POLLING_INTERVAL} 秒后开始查询任务状态...")
        time.sleep(POLLING_INTERVAL)

        # --- 步骤 3: 轮询任务状态 ---
        page_count = 0
        retry_count = 0
        backoff_time = POLLING_INTERVAL
        
        while True:
            try:
                logging.info(f"查询任务状态 for {filename} (Task ID: {task_id})...")
                
                response = requests.get(
                    QUERY_TASK_URL,
                    headers=TASK_HEADERS,
                    params={'task_id': task_id},
                    timeout=QUERY_TIMEOUT
                )
                response.raise_for_status()
                query_result = response.json()
                logging.info(f"查询结果: {query_result}")

                # 重置重试计数器
                retry_count = 0
                backoff_time = POLLING_INTERVAL

                # 检查是否有result_url，如果有说明任务已完成
                result_url = query_result.get('result_url')
                state = query_result.get('state')
                
                if result_url:
                    # 有下载链接说明任务成功完成
                    logging.info(f"任务完成: {task_id}")
                    
                    download_url = result_url
                    api_page_count = query_result.get('total_pages', 0)
                    
                    # 优先使用本地读取的页数，如果本地读取失败再使用API返回的页数
                    page_count = local_page_count if local_page_count > 0 else api_page_count
                    
                    if page_count == 0:
                        logging.warning(f"无法获取 '{filename}' 的页数信息（本地读取和API都失败），测速结果可能不准确。")
                    elif local_page_count > 0 and api_page_count > 0 and local_page_count != api_page_count:
                        logging.info(f"页数不一致: 本地读取{local_page_count}页，API返回{api_page_count}页，使用本地读取结果")
                    
                    break
                    
                elif state == 'FAILURE':
                    err_msg = query_result.get('error', '未知解析错误')
                    base_result['message'] = f"任务失败 for {filename} (Task ID: {task_id}): {err_msg}"
                    return base_result
                    
                elif state in ['PENDING', 'PROCESSING', 'STARTED'] or state is None:
                    # state为None但没有result_url说明还在处理中
                    status_msg = state if state else "处理中"
                    logging.info(f"任务 {task_id} 正在处理中 ({status_msg})...")
                    time.sleep(POLLING_INTERVAL)
                    
                else:
                    base_result['message'] = f"未知的任务状态 '{state}' for {filename} (Task ID: {task_id})"
                    return base_result
                    
            except requests.exceptions.Timeout as e:
                retry_count += 1
                if retry_count > MAX_RETRIES:
                    base_result['message'] = f"查询任务状态超时，重试{MAX_RETRIES}次后放弃 for {filename}: {e}"
                    return base_result
                
                logging.warning(f"查询超时，{backoff_time}秒后重试({retry_count}/{MAX_RETRIES}) for {filename}")
                time.sleep(backoff_time)
                backoff_time *= RETRY_BACKOFF
                
            except requests.exceptions.RequestException as e:
                retry_count += 1
                if retry_count > MAX_RETRIES:
                    base_result['message'] = f"网络请求错误，重试{MAX_RETRIES}次后放弃 for {filename}: {e}"
                    return base_result
                
                logging.warning(f"网络请求错误，{backoff_time}秒后重试({retry_count}/{MAX_RETRIES}) for {filename}: {e}")
                time.sleep(backoff_time)
                backoff_time *= RETRY_BACKOFF

        # --- 步骤 4: 下载结果文件 ---
        if not download_url:
            base_result['message'] = f"任务完成但未找到下载链接 for {filename} (Task ID: {task_id})"
            return base_result

        filename_base, _ = os.path.splitext(filename)
        local_filepath = os.path.join(
            output_dir, f"{filename_base}_result.zip")

        # --- 步骤 4: 下载结果文件（带重试机制） ---
        logging.info(f"开始下载结果: {download_url} -> {local_filepath}")
        download_retry_count = 0
        # 下载重试间隔时间：10秒、30秒、90秒
        download_backoff_times = [30, 60, 120]
        
        while download_retry_count <= MAX_RETRIES:
            try:
                with requests.get(download_url, headers=UPLOAD_HEADERS, stream=True, timeout=120) as r:
                    r.raise_for_status()
                    with open(local_filepath, 'wb') as f:
                        for chunk in r.iter_content(chunk_size=8192):
                            f.write(chunk)
                logging.info(f"文件下载成功: {local_filepath}")
                break
                
            except requests.exceptions.HTTPError as e:
                download_retry_count += 1
                if download_retry_count > MAX_RETRIES:
                    base_result['message'] = f"下载失败，重试{MAX_RETRIES}次后放弃 for {filename}: {e}"
                    return base_result
                
                download_backoff_time = download_backoff_times[download_retry_count - 1]
                if e.response.status_code == 404:
                    logging.warning(f"下载链接404，可能文件还未准备好，{download_backoff_time}秒后重试({download_retry_count}/{MAX_RETRIES}) for {filename}")
                else:
                    logging.warning(f"下载HTTP错误{e.response.status_code}，{download_backoff_time}秒后重试({download_retry_count}/{MAX_RETRIES}) for {filename}")
                
                time.sleep(download_backoff_time)
                
            except requests.exceptions.RequestException as e:
                download_retry_count += 1
                if download_retry_count > MAX_RETRIES:
                    base_result['message'] = f"下载网络错误，重试{MAX_RETRIES}次后放弃 for {filename}: {e}"
                    return base_result
                
                download_backoff_time = download_backoff_times[download_retry_count - 1]
                logging.warning(f"下载网络错误，{download_backoff_time}秒后重试({download_retry_count}/{MAX_RETRIES}) for {filename}: {e}")
                time.sleep(download_backoff_time)

        # --- 步骤 5: 解压文件 ---
        extract_dir = os.path.join(output_dir, filename_base)
        os.makedirs(extract_dir, exist_ok=True)
        
        logging.info(f"开始解压文件: {local_filepath} -> {extract_dir}")
        try:
            with zipfile.ZipFile(local_filepath, 'r') as zip_ref:
                zip_ref.extractall(extract_dir)
            
            # --- 步骤 6: 删除zip文件 ---
            logging.info(f"解压完成，删除zip文件: {local_filepath}")
            os.remove(local_filepath)
            
            return {
                'status': 'success',
                'message': f"成功处理、下载并解压: {filename} -> {extract_dir}",
                'page_count': page_count
            }
            
        except zipfile.BadZipFile as e:
            logging.error(f"zip文件损坏: {local_filepath}, 错误: {e}")
            base_result['message'] = f"zip文件损坏 for {filename}: {e}"
            return base_result
        except Exception as e:
            logging.error(f"解压过程中发生错误: {e}")
            base_result['message'] = f"解压失败 for {filename}: {e}"
            return base_result

    except requests.exceptions.RequestException as e:
        base_result['message'] = f"网络请求错误 for {filename}: {e}"
        return base_result
    except Exception as e:
        base_result['message'] = f"处理过程中发生未知错误 for {filename}: {e}"
        return base_result


def main():
    parser = argparse.ArgumentParser(description="批量上传本地PDF文件进行处理，并下载结果。")
    parser.add_argument('-i', '--input-dir', required=True,
                        help="包含待处理PDF文件的输入文件夹路径。")
    parser.add_argument('-o', '--output-dir', default='results',
                        help="存放下载结果的文件夹路径 (默认: 'results')。")
    parser.add_argument('-w', '--workers', type=int,
                        default=3, help="并发上传的线程数量 (默认: 3)。")
    parser.add_argument('--speed-test', action='store_true',
                        help="执行完成后，打印性能和速度测试报告。")

    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        logging.error(f"错误: 输入文件夹 '{args.input_dir}' 不存在。")
        return

    # 递归搜索所有子文件夹中的PDF文件
    pdf_files = []
    folder_count = 0
    for root, dirs, files in os.walk(args.input_dir):
        folder_count += 1
        for file in files:
            if file.lower().endswith('.pdf'):
                pdf_files.append(os.path.join(root, file))
    
    if not pdf_files:
        logging.warning(f"在文件夹 '{args.input_dir}' 及其子文件夹中没有找到任何PDF文件。")
        return

    logging.info(f"递归搜索了 {folder_count} 个文件夹，找到 {len(pdf_files)} 个PDF文件")
    logging.info(f"准备使用 {args.workers} 个并发线程开始处理...")
    os.makedirs(args.output_dir, exist_ok=True)

    # --- 开始计时 ---
    start_time = datetime.datetime.now()

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_file = {executor.submit(
            process_single_file, pdf_file, args.output_dir): pdf_file for pdf_file in pdf_files}

        for future in tqdm(as_completed(future_to_file), total=len(pdf_files), desc="处理进度"):
            try:
                result = future.result()
                results.append(result)
                logging.info(result['message'])
            except Exception as exc:
                filename = os.path.basename(future_to_file[future])
                logging.error(f"文件 '{filename}' 在执行期间产生了一个严重异常: {exc}")
                results.append(
                    {'status': 'failure', 'message': str(exc), 'page_count': 0})

    # --- 结束计时 ---
    end_time = datetime.datetime.now()
    total_duration = end_time - start_time

    logging.info("所有任务处理完毕！")

    # --- 如果开启了测速模式，则打印报告 ---
    if args.speed_test:
        total_files = len(pdf_files)
        successful_files = sum(1 for r in results if r['status'] == 'success')
        failed_files = total_files - successful_files
        total_pages_processed = sum(r['page_count']
                                    for r in results if r['status'] == 'success')

        duration_seconds = total_duration.total_seconds()

        if duration_seconds > 0 and total_pages_processed > 0:
            pages_per_second = total_pages_processed / duration_seconds
            seconds_per_page = duration_seconds / total_pages_processed
        else:
            pages_per_second = 0
            seconds_per_page = float('inf')

        print("\n" + "="*25 + " 性能测试报告 " + "="*25)
        print(f"并发线程数:         {args.workers}")
        print(f"总文件数:           {total_files}")
        print(f"  - 成功:           {successful_files}")
        print(f"  - 失败:           {failed_files}")
        print("-" * 65)
        print(f"总处理页数:         {total_pages_processed} 页")
        print(f"总耗时:             {str(total_duration).split('.')[0]} (时:分:秒)")
        print("-" * 65)
        if pages_per_second > 0:
            print(f"平均处理速度:       {pages_per_second:.2f} 页/秒")
            print(f"平均每页耗时:       {seconds_per_page:.3f} 秒/页")
        else:
            print("平均处理速度:       无法计算 (总页数或总耗时为0)")
            if total_pages_processed == 0 and successful_files > 0:
                print(">>> 提示: 未能从API获取任何文件的页数信息，请检查脚本中的 'total_pages' 字段是否正确。")
        print("="*65 + "\n")


if __name__ == "__main__":
    main()
