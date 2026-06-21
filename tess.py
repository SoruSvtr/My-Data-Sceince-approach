def read_book(title_path) -> str:
    '''
    Read a book and return it as a string.
    '''
    
    with open(title_path, "r", encoding="utf-8") as current_file:
        text = current_file.read()
        
        text = text.replace('\n', '').replace('\r', '')
        
    return text