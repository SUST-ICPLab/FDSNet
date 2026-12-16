import os
import torch
import numpy as np
import random
from PIL import Image
import sys

sys.dont_write_bytecode = True


def pil_loader(path):
    with open(path, 'rb') as f:
        with Image.open(f) as img:
            return img.convert('RGB')


def default_loader(path):
    return pil_loader(path)


def get_episodelist_from_folder(mode_dir, episode_num, way_num, shot_num, query_num):
    data_list = []
    class_img_dict = {}
    if not os.path.exists(mode_dir):
        print(f"Error: {mode_dir} does not exist.")
        sys.exit(1)

    classes = [d for d in os.listdir(mode_dir) if os.path.isdir(os.path.join(mode_dir, d))]
    if len(classes) < way_num:
        print(f"Error: {mode_dir} contains {len(classes)} classes, which is less than the {way_num}-way requirement.")
        sys.exit(1)

    for cls in classes:
        cls_path = os.path.join(mode_dir, cls)
        valid_images = [os.path.join(cls_path, f) for f in os.listdir(cls_path) if
                        f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if len(valid_images) >= (shot_num + query_num):
            class_img_dict[cls] = valid_images

    class_list = list(class_img_dict.keys())
    if len(class_list) < way_num:
        print(f"Error: Only {len(class_list)} classes meet the sample count requirement.")
        sys.exit(1)

    e = 0
    while e < episode_num:
        episode = []
        e += 1
        temp_list = random.sample(class_list, way_num)
        label_num = -1
        for item in temp_list:
            label_num += 1
            imgs_set = class_img_dict[item]
            selected_imgs = random.sample(imgs_set, shot_num + query_num)
            support_imgs = selected_imgs[:shot_num]
            query_imgs = selected_imgs[shot_num:]
            data_files = {
                "query_img": query_imgs,
                "support_set": support_imgs,
                "target": label_num
            }
            episode.append(data_files)
        data_list.append(episode)
    return data_list


class Imagefolder_csv(object):
    def __init__(self, data_dir="", mode="train", image_size=84, data_name="miniImageNet",
                 transform=None, loader=default_loader, gray_loader=None,
                 episode_num=1000, way_num=5, shot_num=5, query_num=5):
        super(Imagefolder_csv, self).__init__()
        self.episode_num = episode_num
        self.way_num = way_num
        self.shot_num = shot_num
        self.query_num = query_num
        self.mode_dir = os.path.join(data_dir, mode)
        self.data_list = get_episodelist_from_folder(
            self.mode_dir, self.episode_num, self.way_num, self.shot_num, self.query_num
        )
        self.transform = transform
        self.loader = loader

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index):
        episode_files = self.data_list[index]
        query_images = []
        query_targets = []
        support_images = []
        support_targets = []
        for i in range(len(episode_files)):
            data_files = episode_files[i]
            query_dir = data_files['query_img']
            for j in range(len(query_dir)):
                temp_img = self.loader(query_dir[j])
                if self.transform is not None:
                    temp_img = self.transform(temp_img)
                query_images.append(temp_img)

            temp_support = []
            support_dir = data_files['support_set']
            for j in range(len(support_dir)):
                temp_img = self.loader(support_dir[j])
                if self.transform is not None:
                    temp_img = self.transform(temp_img)
                temp_support.append(temp_img)

            support_images.append(torch.stack(temp_support, dim=0))
            target = data_files['target']
            query_targets.extend(np.tile(target, len(query_dir)))
            support_targets.extend(np.tile(target, len(support_dir)))

        query_images = torch.stack(query_images, dim=0)
        support_images = torch.stack(support_images, dim=0)
        query_targets = torch.tensor(query_targets).long()
        support_targets = torch.tensor(support_targets).long()
        return query_images, query_targets, support_images, support_targets