# pointnet.py
# PyTorch implementation of PointNet (classification + segmentation)
# Tested with PyTorch >= 1.7
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv1d_bn(in_ch, out_ch, kernel_size=1):
    return nn.Sequential(
        nn.Conv1d(in_ch, out_ch, kernel_size, bias=False),
        nn.BatchNorm1d(out_ch),
        nn.ReLU(inplace=True)
    )


class TNet(nn.Module):
    """
    Input/Feature T-Net as in PointNet.
    For input transform (k=3) or feature transform (k=64).
    Returns a k x k transformation matrix per batch.
    """
    def __init__(self, k=3):
        super().__init__()
        self.k = k

        self.conv1 = conv1d_bn(k, 64)
        self.conv2 = conv1d_bn(64, 128)
        self.conv3 = conv1d_bn(128, 1024)

        self.fc1 = nn.Linear(1024, 512, bias=False)
        self.bn1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, 256, bias=False)
        self.bn2 = nn.BatchNorm1d(256)
        self.fc3 = nn.Linear(256, k * k)

        # initialize fc3 to produce identity transform at the start
        nn.init.zeros_(self.fc3.weight)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, x):
        """
        x: (B, k, N)
        returns: transform matrix (B, k, k)
        """
        B = x.size(0)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)  # (B,1024,N)
        x = torch.max(x, 2)[0]  # (B,1024)

        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.fc3(x)  # (B, k*k)

        id_matrix = torch.eye(self.k, requires_grad=True, device=x.device).view(1, self.k * self.k)
        x = x + id_matrix  # bias towards identity
        x = x.view(B, self.k, self.k)
        return x


class PointNetFeat(nn.Module):
    """
    Extracts global and per-point features.
    If global_feat=True returns (B, 1024) global vector and optionally point features.
    If global_feat=False returns per-point features for segmentation (B, 1088, N) by concat of point features and global.
    """
    def __init__(self, global_feat=True, feature_transform=False):
        super().__init__()
        self.stn = TNet(k=3)
        self.feature_transform = feature_transform
        if feature_transform:
            self.fstn = TNet(k=64)
        self.conv1 = conv1d_bn(3, 64)
        self.conv2 = conv1d_bn(64, 64)
        self.conv3 = conv1d_bn(64, 64)
        self.conv4 = conv1d_bn(64, 128)
        self.conv5 = conv1d_bn(128, 1024)
        self.global_feat = global_feat

    def forward(self, x):
        """
        x: (B, 3, N)
        returns:
            if global_feat: (global_feat (B,1024), trans, trans_feat)
            else: (pointfeat (B, 1088, N), trans, trans_feat)
        """
        B, _, N = x.size()
        trans = self.stn(x)  # (B,3,3)
        x = x.transpose(2, 1)  # (B,N,3)
        x = torch.bmm(x, trans)  # apply input transform
        x = x.transpose(2, 1)  # (B,3,N)

        x = self.conv1(x)  # (B,64,N)
        x = self.conv2(x)  # (B,64,N)

        trans_feat = None
        if self.feature_transform:
            # feature transform is applied to 64-dim features after conv2
            f = x  # (B,64,N)
            f_trans = self.fstn(f)
            f = f.transpose(2, 1)
            f = torch.bmm(f, f_trans)
            f = f.transpose(2, 1)
            x = f
            trans_feat = f_trans

        pointfeat = x  # (B,64,N)
        x = self.conv3(x)  # (B,64,N)
        x = self.conv4(x)  # (B,128,N)
        x = self.conv5(x)  # (B,1024,N)
        x = torch.max(x, 2)[0]  # (B,1024)

        if self.global_feat:
            return x, trans, trans_feat  # global feature
        else:
            # expand global to per-point and concat with pointfeat
            x_expand = x.view(B, 1024, 1).repeat(1, 1, N)  # (B,1024,N)
            feat = torch.cat([pointfeat, x_expand], 1)  # (B,1088,N)
            return feat, trans, trans_feat


class PointNetCls(nn.Module):
    """
    Classification head.
    """
    def __init__(self, k=40, feature_transform=False):
        super().__init__()
        self.feature_transform = feature_transform
        self.feat = PointNetFeat(global_feat=True, feature_transform=feature_transform)
        self.fc1 = nn.Linear(1024, 512, bias=False)
        self.bn1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, 256, bias=False)
        self.bn2 = nn.BatchNorm1d(256)
        self.fc3 = nn.Linear(256, k)
        self.dropout = nn.Dropout(p=0.3)

    def forward(self, x):
        """
        x: (B, 3, N)
        returns: logits (B, k), trans (B,3,3), trans_feat (B,64,64) or None
        """
        x, trans, trans_feat = self.feat(x)
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.bn2(self.dropout(self.fc2(x))))
        x = self.fc3(x)
        return x, trans, trans_feat


class PointNetSeg(nn.Module):
    """
    Segmentation head (per-point classification).
    nclasses: number of segmentation labels per point
    """
    def __init__(self, nclasses, feature_transform=False):
        super().__init__()
        self.feature_transform = feature_transform
        self.feat = PointNetFeat(global_feat=False, feature_transform=feature_transform)

        # conv layers for segmentation
        self.conv1 = conv1d_bn(1088, 512)
        self.conv2 = conv1d_bn(512, 256)
        self.conv3 = conv1d_bn(256, 128)
        self.conv4 = nn.Conv1d(128, nclasses, 1)  # output logits per point

    def forward(self, x):
        """
        x: (B, 3, N)
        returns: per-point logits (B, nclasses, N), trans, trans_feat
        """
        x, trans, trans_feat = self.feat(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)  # (B,nclasses,N)
        return x, trans, trans_feat


def feature_transform_regularizer(trans):
    """
    Encourages trans to be close to orthogonal: ||I - A * A^T||^2
    trans: (B, K, K)
    returns scalar loss
    """
    B, K, _ = trans.size()
    device = trans.device
    I = torch.eye(K, device=device).unsqueeze(0).repeat(B, 1, 1)
    # A * A^T
    prod = torch.bmm(trans, trans.transpose(2, 1))
    diff = prod - I
    loss = torch.mean(torch.sum(diff ** 2, dim=(1, 2)))
    return loss

