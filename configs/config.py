class Config:
    model = 'convlstm'
    num_classes = 101
    
    input_dim = 3
    hidden_dim = [64, 128, 256]
    kernel_size = [3, 3]
    num_layers = 3
    dropout = 0.5
    
    epochs = 50
    batch_size = 8
    lr = 0.001
    momentum = 0.9
    weight_decay = 1e-4
    nesterov = True
    lr_steps = [20, 30, 40]
    lr_gamma = 0.1
    clip_gradient = 10.0
    
    val_split = 0.1
    val_drop_last = True
    
    clip_len = 16
    frame_interval = 1
    image_size = 112
    
    num_workers = 4
    pin_memory = True
    
    print_freq = 10
    eval_freq = 1
    save_freq = 5
    
    data_dir = ''
    annotation_dir = ''
    split_id = 1
    
    seed = 42
    annotation_dir = ''
    split_id = 1
    
    seed = 42