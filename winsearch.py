import faiss
import numpy as np
import argparse
import pandas as pd
import numpy as np
import os
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
from torch import device as torch_device, cuda as torch_cuda, no_grad
from sentence_transformers import SentenceTransformer
from make_parse_tree_multi import FileTreeExplorer
import csv


device = torch_device("cuda" if torch_cuda.is_available() else "cpu")
if device=='cpu':
    print("can't use gpu, using cpu")
# Define a custom dataset class
class FileDataset(Dataset):
    def __init__(self, dataframe, max_length=64):
        self.data = dataframe
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text = self.data.loc[idx, "file_or_directory_name"]
        return idx, text

def find_max_batch_size(dataset, model, max_batch_size=2048, shuffle=False):
    """
    Dynamically find the maximum batch size that fits in GPU memory.
    """
    batch_size = max_batch_size

    while batch_size > 0:
        try:
            # Initialize DataLoader with current batch size
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
            
            # Test one forward pass with the current batch size
            with no_grad():
                for batch in dataloader:
                    indices, inputs = batch
                    _ = model.encode(list(inputs))
                    break  # Exit after testing one batch
            print(f"Batch size {batch_size} fits in GPU memory.")
            return batch_size  # Return the largest working batch size
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"Batch size {batch_size} caused OOM, reducing batch size.")
                torch_cuda.empty_cache()  # Clear CUDA memory
                batch_size //= 2  # Reduce batch size by half
            else:
                raise e  # Raise other runtime errors

    raise ValueError("No batch size fits in GPU memory!")



def get_embeddings(args):
    df = pd.read_csv('file_tree.csv', na_values=['', 'null', 'NaN'])
    df.loc[48833, 'file_or_directory_name']
    df['file_or_directory_name'] = df['file_or_directory_name'].replace({np.nan: 'None'})
    model = SentenceTransformer(args.model_name, device=device)

    #bert_pipeline = pipeline('feature-extraction', model=args.model_name, device=0)

    # Create dataset and dataloader
    dataset = FileDataset(df)

    # Find the largest batch size that fits in VRAM
    optimal_batch_size = find_max_batch_size(dataset, model, max_batch_size=4096)

    dataloader = DataLoader(dataset, batch_size=optimal_batch_size, shuffle=False)

    # Process each batch and store embeddings
    embeddings = []

    with no_grad():
        for batch in tqdm(dataloader, desc="Processing Batches"):
            indices, inputs = batch
            
            # Forward pass to get embeddings
            cls_embeddings = model.encode(list(inputs))
            #features = model.encode(list(inputs))
            #bert_pipeline(list(inputs))
            #features=np.array(features)
            #cls_embeddings = features[:, 0]  # Extract [CLS] token embeddings

            # Save embeddings along with indices
            for idx, embedding in zip(indices, cls_embeddings):
                embeddings.append((idx.item(), embedding))

    # Attach embeddings to the dataframe
    embedding_dict = dict(embeddings)
    df['embedding'] = df.index.map(embedding_dict)
    df.to_pickle(f"embeddings/{args.model_name.replace('/', '_')}.pkl")
    return df

def get_data(args):
    df = pd.read_csv('file_tree.csv', na_values=['', 'null', 'NaN'])
    df['file_or_directory_name'] = df['file_or_directory_name'].replace({np.nan: 'None'})



    # Define a list of extensions to keep
    valid_extensions = ['exe', 'doc', 'docx', 'hwp', 'hwpx', 'pptx', 'jpg', 'png', 'gif']

    # Helper function to check if the name is "simple" and if it's a file with valid extensions
    def is_simple_or_valid_file(row):
        name = row['file_or_directory_name']
        # Check if the name is "simple" (no dashes or complex structure for directories)
        is_simple = '-' not in name or name.replace('-', '').replace('_', '').isdigit()
        # Check if it's a valid file with the allowed extensions
        is_valid_file = any(name.lower().endswith(f".{ext}") for ext in valid_extensions)
        return is_simple and is_valid_file

    # Apply the filter
    filtered_df = df[df.apply(is_simple_or_valid_file, axis=1)]

    # Reset index
    #filtered_df.reset_index(drop=True, inplace=True)

    # Display the filtered DataFrame
    filtered_df
    # Calculate frequency of each filename
    filename_counts = filtered_df['file_or_directory_name'].value_counts()

    # Calculate the 90th percentile as the threshold frequency (top 10% of normal distribution)
    threshold = 2

    # Filter DataFrame based on the threshold
    frequent_filenames = filename_counts[filename_counts >= threshold].index
    #filtered_df_nd_up = filtered_df[filtered_df['file_or_directory_name'].isin(frequent_filenames)].reset_index(drop=True)
    filtered_df_nd_up = filtered_df[filtered_df['file_or_directory_name'].isin(frequent_filenames)]
    frequent_filenames = filename_counts[filename_counts < threshold].index
    #filtered_df_nd_do = filtered_df[dffiltered_df['file_or_directory_name'].isin(frequent_filenames)].reset_index(drop=True)
    filtered_df_nd_do = filtered_df[filtered_df['file_or_directory_name'].isin(frequent_filenames)]

    # Load the DataFrame from the pickle file
    if args.model_name.replace('/', '_')+'.pkl' in os.listdir('embeddings'):
        embeddings = pd.read_pickle(f"embeddings/{args.model_name.replace('/', '_')}.pkl")
    else:
        embeddings = get_embeddings(args)

    return embeddings.iloc[filtered_df_nd_do.index]

def display_menu(id=0):
    if id==0:
        print("\n=== 설정 메뉴 ===")
        print("1. Top k 설정")
        print("2. Mode 설정")
        print("0. 종료")
        print("=================")
    elif id==1:
        print("\n=== 모드 종류 ===")
        print("1. 전체 검색")
        print("2. 키워드필터")
        print("=================")
    elif id==2:
        print("=============================================")
        print("다분야 데이터 질의를 이해하는 윈도우 서치 인터페이스")
        print("=============================================")
    
def main(args):
    print('loading...')
    embeddings = get_data(args)

    # 파일명 임베딩 로드
    file_embeddings = np.vstack(embeddings['embedding'].values)  # 모든 파일명 임베딩 벡터
    file_paths = embeddings.reset_index()['absolute_path']  # 각 벡터에 해당하는 절대 경로
    # Faiss 인덱스 생성 및 데이터 추가
    dimension = file_embeddings.shape[1]  # 벡터 차원
    index = faiss.IndexFlatIP(dimension)
    faiss.normalize_L2(file_embeddings) # vector를 add하기 전에 normalize_L2
    index.add(file_embeddings)

    # 인덱스 저장
    faiss.write_index(index, "file_index.faiss")

    #bert_pipeline = pipeline('feature-extraction', model=args.model_name, device=0)
    model = SentenceTransformer(args.model_name, device=device)

    os.system('cls')
    display_menu(id=2)

    k=10
    modes=['전체 검색', '키워드필터']
    mode=0
    while True:
        print("\n=============================================")
        input_text = input(f"{modes[mode]} (설정을 원하면 '설정' 입력, 종료하려면 '종료')\n: ")
        if input_text == '설정':
            while True:
                display_menu()
                try:
                    choice = input("메뉴를 선택하세요: ").strip()
                    if choice == '1':
                        while True:
                            try:
                                k_ = int(input(f"Top k 설정 (현재 {k}): ").strip())
                                assert k_>0 , 'invalid k'
                                k=k_
                                print(f"Top k가 {k}로 설정되었습니다.")
                                break
                            except ValueError:
                                print("유효한 정수를 입력하세요.")
                            except AssertionError:
                                print("유효한 정수를 입력하세요.")

                    elif choice == '2':
                        while True:
                            try:
                                display_menu(id=1)  
                                mode_ = int(input(f"모드를 선택하세요 (현재: {modes[mode]})").strip())-1
                                assert mode_ in [0, 1], 'invalid mode'
                                mode = mode_
                                print(f"Mode가 '{modes[mode]}'로 설정되었습니다.")
                                break
                            except ValueError:
                                print("유효한 정수를 입력하세요.")
                            except AssertionError:
                                print("1~2의 값을 선택해주세요")

                    elif choice == '0':
                        print("설정 메뉴를 종료합니다.")
                        break
                    else:
                        print("올바른 메뉴 번호를 입력하세요.")
                except Exception as e:
                    print(f"오류 발생: {e}")
        elif input_text == '종료':
            print("프로그램을 종료합니다.")
            break
        #query_embedding = bert_pipeline(input_text)[0][0]
        query_embedding = model.encode(input_text)
        query_embedding = query_embedding/np.linalg.norm(query_embedding)
        D, I = index.search(np.array([query_embedding]), k=k)  # k는 상위 5개 결과
        print("검색 결과")

        # 결과 매핑
        results = [file_paths[i] for i in I[0]]
        if mode==0:
            for idx, (result, d) in enumerate(zip(results, D[0])):
                print(f"{idx+1}.", result)
            # Keyword filtering
        elif mode==1:
            keywords = model.tokenizer.tokenize(input_text)
            keywords = [key.strip('▁') for key in keywords]
            while '' in keywords:
                keywords.remove('')
            #print(keywords)
            filtered_results = [result for result in results if any(keyword.strip() in result for keyword in keywords)]
            
            # Display filtered results
            if filtered_results:
                for idx, result in enumerate(filtered_results):
                    print(idx + 1, result)
            else:
                print("키워드에 맞는 결과가 없습니다")
        

if __name__=='__main__':
    parser = argparse.ArgumentParser(description="Training script with wandb integration")

    parser.add_argument("--model_name", type=str, default='fender2758/paraphrase-multilingual-MiniLM-L12-v2-winsearch', help="bert_model_name")
    args = parser.parse_args()

    if not os.path.isfile('file_tree.txt'):
        print('Making filetree..')
        root_directory = "C:\\"

        explorer = FileTreeExplorer(root_directory, num_threads=8)
        explorer.start()

        # 파일 트리 결과
        with open('file_tree.txt', 'w', encoding='utf-8') as f:
            for path in tqdm(explorer.get_results(), desc='Writing file tree'):
                f.write(path+'\n')
                
    if not os.path.isfile('file_tree.csv'):
        output_csv = "file_tree.csv"

        with open('file_tree.txt', "r", encoding="utf-8") as file:
            lines = file.readlines()

        data = []
        dirs = []
        for line in tqdm(lines, desc='Making file system'):
            line = line.strip()
            if line:  # Skip empty lines
                file_or_directory_name = os.path.basename(line)
                data.append({"absolute_path": line, "file_or_directory_name": file_or_directory_name})

        # Write the data to a CSV file
        with open(output_csv, "w", encoding="utf-8", newline="") as csvfile:
            fieldnames = ["absolute_path", "file_or_directory_name"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

            writer.writeheader()
            writer.writerows(data)
            
    if not os.path.isdir('embeddings'):
        os.makedirs('embeddings')
    main(args)