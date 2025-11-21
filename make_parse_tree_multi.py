import os
import threading
from queue import deque
from time import sleep
import ctypes
from tqdm import tqdm

class FileTreeExplorer:
    def __init__(self, root_dir, num_threads=4):
        self.root_dir = root_dir
        self.num_threads = num_threads
        self.stacks = [deque() for _ in range(num_threads)]
        self.stacks[0].append(root_dir)  # Start with the root directory in the first thread's stack
        self.lock = threading.Lock()
        self.threads = []
        self.results = []  # To store the file tree
        self.results_lock = threading.Lock()

        # Get total disk size
        total = ctypes.c_ulonglong(0)
        free = ctypes.c_ulonglong(0)
        ctypes.windll.kernel32.GetDiskFreeSpaceExW(
            ctypes.c_wchar_p(self.root_dir),
            None,
            ctypes.pointer(total),
            ctypes.pointer(free),
        )
        self.total_size = total.value

        # Progress bar shared across threads
        self.progress_bar = tqdm(total=self.total_size, desc="Scanning Files", unit="B", unit_scale=True, unit_divisor=1024)

    def explore_directory(self, thread_id):
        stack = self.stacks[thread_id]

        while True:
            if stack:
                current_dir = stack.pop()
                try:
                    with os.scandir(current_dir) as entries:
                        if len(os.listdir(current_dir))>500:
                            with self.results_lock:
                                self.results.append(current_dir+'\over1000')
                        else:
                            for entry in entries:
                                if entry.is_file(follow_symlinks=False):
                                    try:
                                        # Update progress bar with file size
                                        file_size = entry.stat().st_size
                                        self.progress_bar.update(file_size)
                                    except (PermissionError, FileNotFoundError):
                                        pass

                                # Add directories to the stack
                                elif entry.is_dir(follow_symlinks=False):
                                    stack.append(entry.path)

                                # Save the file or directory path
                                with self.results_lock:
                                    self.results.append(entry.path)
                except PermissionError:
                    pass
            else:
                # If the stack is empty, request work from other threads
                if not self.request_work(thread_id):
                    break  # No more work, exit thread

    def request_work(self, thread_id):
        with self.lock:
            for i in range(self.num_threads):
                if i != thread_id and self.stacks[i]:
                    # Give half of another thread's stack to the requesting thread
                    other_stack = self.stacks[i]
                    if len(other_stack) > 1:
                        half_stack_size = len(other_stack) // 2
                        # Move half the items from other_stack to the requesting thread's stack
                        for _ in range(half_stack_size):
                            self.stacks[thread_id].append(other_stack.pop())
                        return True
        return False  # No work available

    def start(self):
        for i in range(self.num_threads):
            thread = threading.Thread(target=self.explore_directory, args=(i,))
            self.threads.append(thread)
            thread.start()

        for thread in self.threads:
            thread.join()
        # Close the progress bar when done
        
        remaining_progress = self.total_size - self.progress_bar.n
        if remaining_progress > 0:
            for i in range(10):
                self.progress_bar.update(remaining_progress//10)
        remaining_progress = self.total_size - self.progress_bar.n
        if remaining_progress > 0:
            self.progress_bar.update(remaining_progress)

        self.progress_bar.close()

    def get_results(self):
        return self.results


if __name__ == "__main__":
    root_directory = "C:\\"

    explorer = FileTreeExplorer(root_directory, num_threads=8)
    explorer.start()

    # Print the results
    with open('file_tree_multi.txt', 'w', encoding='utf-8') as f:
        for path in tqdm(explorer.get_results()):
            f.write(path+'\n')
