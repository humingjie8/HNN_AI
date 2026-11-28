def build_dataloaders(opt, pin_memory: bool = False):
    """Unified dataset dispatcher supporting polyp segmentation and CIFAR-100 classification."""
    dataset_name = opt.dataset.lower()
    if dataset_name == 'polyp':
        from .polyp_dataset import get_loaders

        test_ratio = max(0.0, 1.0 - opt.train_ratio - opt.val_ratio)
        return get_loaders(
            dataroot=opt.data_root,
            batchsize=opt.batchsize,
            trainsize=opt.trainsize,
            ratio_set=[opt.train_ratio, opt.val_ratio, test_ratio],
            num_workers=opt.num_workers,
            pin_memory=pin_memory,
            seed=opt.seed,
            shuffle_train=opt.shuffle_train,
        )
    if dataset_name == 'cifar100':
        from .cifar100_dataset import get_cifar100_loaders

        return get_cifar100_loaders(
            dataroot=opt.data_root,
            batchsize=opt.batchsize,
            split=opt.cifar_split,
            task_num=opt.task_num,
            num_workers=opt.num_workers,
            pin_memory=pin_memory,
            seed=opt.seed,
            shuffle_train=opt.shuffle_train,
            download=(not opt.no_download),
        )
    raise ValueError(f'Unsupported dataset: {opt.dataset}')


def get_loaders(*args, **kwargs):
    from .polyp_dataset import get_loaders as _get_loaders

    return _get_loaders(*args, **kwargs)


def get_image_mask_folder_paths(*args, **kwargs):
    from .polyp_dataset import get_image_mask_folder_paths as _get_paths

    return _get_paths(*args, **kwargs)


__all__ = ['build_dataloaders', 'get_loaders', 'get_image_mask_folder_paths']
