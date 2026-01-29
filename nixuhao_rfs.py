import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import os
import os, tempfile
import tensorflow as ts
import matplotlib.pyplot as plt
import celltypist
from celltypist import models
import umap
import scrublet as scr
import gc
import glob
import scipy  # 添加这一行
from scipy import sparse  # 这是您需要的
import scipy.sparse
import anndata

np.random.seed(1)
sc.settings.verbosity = 1            # verbosity: errors (0), warnings (1), info (2), hints (3)
sc.logging.print_header()
sc.settings.set_figure_params(dpi=80, facecolor='white') #no in cuidawei machine
# 设置工作目录


adata_new_HCC_Treg = sc.read_h5ad("/mnt/data/wangyuliang/HCC_treg_ratio_RFS.h5ad")
adata_new_HCC_Treg = adata_new_HCC_Treg.raw.to_adata()
adata_new_HCC_Treg.write_h5ad("/mnt/data/wangyuliang/HCC_treg_ratio_RFS_raw.h5ad",compression='gzip')
adata_new_HCC_Treg = sc.read_h5ad("/home/szy/projects/WES/HCC_treg_ratio_RFS.h5ad")
adata_new_HCC_Treg = adata_new_HCC_Treg.raw.to_adata()
adata_new_HCC_Treg.write_h5ad("/home/szy/projects/WES/HCC_treg_ratio_RFS_raw.h5ad",compression='gzip')

meta_df = pd.DataFrame({
    'Cell': adata_new_HCC_Treg.obs_names,  # 细胞ID/barcode
    'cell_type': adata_new_HCC_Treg.obs['new_clusters'],
    'group': adata_new_HCC_Treg.obs['Treg_ratio_status']
})

# 保存为制表符分隔的文件
meta_df.to_csv('/mnt/data/wangyuliang/HCC_treg_ratio_rfs_meta.txt', sep='\t', index=False)
# 检查是否有raw数据
if adata_new_HCC_Treg.raw is not None:
    print("发现raw数据，使用raw数据生成h5ad文件")
    
    # 获取raw数据
    raw_counts = adata_new_HCC_Treg.raw.X
    gene_names = adata_new_HCC_Treg.raw.var_names
    
    # 如果原始数据是稀疏矩阵，转换为密集矩阵（可选，根据需要）
    if scipy.sparse.issparse(raw_counts):
        raw_counts_dense = raw_counts.toarray()
    else:
        raw_counts_dense = raw_counts
    
    # 创建一个新的AnnData对象
    # 注意：AnnData通常期望行为观测（细胞），列为变量（基因），所以这里需要转置
    new_adata = anndata.AnnData(
        X=raw_counts_dense,  # 细胞×基因矩阵
        var=pd.DataFrame(index=gene_names),  # 基因信息
        obs=pd.DataFrame(index=adata_new_HCC_Treg.obs_names)  # 细胞信息
    )
    
    # 保存为h5ad格式
    output_path = '/mnt/data/wangyuliang/HCC_treg_ratio_rfs_counts.h5ad'
    new_adata.write(output_path)
    
    print(f"h5ad文件已生成，包含 {new_adata.n_vars} 个基因和 {new_adata.n_obs} 个细胞")
    print(f"文件保存路径: {output_path}")
    
else:
    print("没有raw数据，请使用adata.X")
    
from cellphonedb.src.core.methods import cpdb_statistical_analysis_method
cpdb_file_path = '/mnt/data/wangyuliang/cpdb/v5.0.0/cellphonedb.zip'
meta_file_path = '/mnt/data/wangyuliang/HCC_treg_ratio_rfs_meta.txt'
counts_file_path = '/mnt/data/wangyuliang/HCC_treg_ratio_rfs_counts.h5ad'
out_path = '/mnt/data/wangyuliang/cpdb_rfs'
cpdb_results = cpdb_statistical_analysis_method.call(
    cpdb_file_path = cpdb_file_path,                            # mandatory: CellphoneDB database zip file.
    meta_file_path = meta_file_path,                            # mandatory: tsv file defining barcodes to cell label.
    counts_file_path = counts_file_path,   
    counts_data = 'hgnc_symbol',# mandatory: tsv file with DEG to account.
    score_interactions = True,                                  # optional: whether to score interactions or not. 
    threshold = 0.1,                                            # defines the min % of cells expressing a gene for this to be employed in the analysis.
    result_precision = 3,                                       # Sets the rounding for the mean values in significan_means.
    separator = '|',                                            # Sets the string to employ to separate cells in the results dataframes "cellA|CellB".
    debug = False,                                              # Saves all intermediate tables emplyed during the analysis in pkl format.
    output_path = out_path,                                     # Path to save results
    output_suffix = None,                                       # Replaces the timestamp in the output files by a user defined string in the  (default: None)
    threads = 10
    )

adata_new_HCC_Treg = adata_new_HCC_Treg[adata_new_HCC_Treg.obs['new_clusters'].isin(["Treg"]),:]
adata_new_HCC_Treg = adata_new_HCC_Treg.raw.to_adata()
sc.pp.normalize_total(adata_new_HCC_Treg, target_sum=1e4)
sc.pp.log1p(adata_new_HCC_Treg)
sc.pp.highly_variable_genes(adata_new_HCC_Treg, min_mean=0.0125, max_mean=3, min_disp=0.5)
sc.pl.highly_variable_genes(adata_new_HCC_Treg)
adata_new_HCC_Treg.raw = adata_new_HCC_Treg
adata_new_HCC_Treg = adata_new_HCC_Treg[:, adata_new_HCC_Treg.var.highly_variable]
sc.pp.regress_out(adata_new_HCC_Treg, ['total_counts', 'pct_counts_mt'])
sc.pp.scale(adata_new_HCC_Treg, max_value=10)
sc.tl.pca(adata_new_HCC_Treg, svd_solver='arpack')
sc.pl.pca_variance_ratio(adata_new_HCC_Treg, log=True)
sc.pp.neighbors(adata_new_HCC_Treg, n_neighbors=10, n_pcs=40)
sc.tl.leiden(adata_new_HCC_Treg)
sc.tl.paga(adata_new_HCC_Treg)
sc.pl.paga(adata_new_HCC_Treg, plot=False)  # remove `plot=False` if you want to see the coarse-grained graph
sc.tl.umap(adata_new_HCC_Treg, init_pos='paga')
sc.external.pp.bbknn(adata_new_HCC_Treg, batch_key="batch")
sc.tl.umap(adata_new_HCC_Treg)
sc.tl.leiden(adata_new_HCC_Treg)
sc.tl.rank_genes_groups(adata_new_HCC_Treg, "leiden", method="wilcoxon")
# del adata_new_HCC_Treg.uns["leiden_colors"]
# del adata_new_HCC_Treg.uns["batch_colors"]
plt.figure(figsize=(12, 10))
sc.pl.umap(adata_new_HCC_Treg, color=["leiden","batch"],legend_loc='on data')
plt.savefig("/mnt/data/wangyuliang/scanpy_TREG_rfs_umap_001.pdf",bbox_inches='tight')
plt.figure(figsize=(12, 10))
sc.pl.umap(adata_new_HCC_Treg, color=["leiden","batch"])
plt.savefig("/mnt/data/wangyuliang/scanpy_TREG_rfs_umap_002.pdf",bbox_inches='tight')
plt.figure(figsize=(12, 10))
sc.pl.rank_genes_groups(adata_new_HCC_Treg, n_genes=25, sharey=False)
plt.savefig("/mnt/data/wangyuliang/scanpy_TREG_rfs_marker_001.pdf",bbox_inches='tight')
deg=sc.get.rank_genes_groups_df(adata_new_HCC_Treg,group=None)
deg.to_csv('/mnt/data/wangyuliang/scanpy_TREG_rfs_marker.csv') 

marker_genes = [
    *["FOXP3","IL2RA","CD3G","CD3E","CD4","CD8A","IKZF2","CD14","CD68","C1QA","CD19","CD79A","CD79B","MS4A1","KRT19","EPCAM","VWF","CSF3R","CLEC10A","TPSAB1","COL1A1"],
]
plt.figure(figsize=(12, 10))
sc.pl.dotplot(adata_new_HCC_Treg, marker_genes, groupby="leiden")
plt.savefig("/mnt/data/wangyuliang/scanpy_TREG_rfs_marker_002.pdf",bbox_inches='tight')

plt.figure(figsize=(8, 8))
ax = pd.crosstab(adata_new_HCC_Treg.obs['Treg_ratio_status'], adata_new_HCC_Treg.obs['leiden'], normalize='index').plot(kind='bar', xlabel='', stacked=True)

# 设置图例的位置，将其放置在图片的右侧
ax.legend(loc='upper left', bbox_to_anchor=(1, 1))

# 显示图形
plt.tight_layout()  # 自动调整布局以避免遮挡

plt.show()
plt.savefig("/mnt/data/wangyuliang/scanpy_ratio_Treg_rfs_ratio_001.pdf",bbox_inches='tight')

adata_new_HCC_Treg  = adata_new_HCC_Treg[adata_new_HCC_Treg.obs['leiden'].isin(['0',"1","2","3","4","5","7"]),:]
old_to_new = {
  "0":"Active Treg",  
  "1":"Tfr",
  "2":"Pre Treg",
  "3":"Active Treg",
  "4":"Pre Treg",
  "5":"Stress Treg",
  "7":"Fragile Treg"
} 
adata_new_HCC_Treg.obs['new_clusters'] = (
    adata_new_HCC_Treg.obs['leiden'].map(old_to_new).astype("category")
  )
plt.figure(figsize=(8, 8))
ax = pd.crosstab(adata_new_HCC_Treg.obs['Treg_ratio_status'], adata_new_HCC_Treg.obs['new_clusters'], normalize='index').plot(kind='bar', xlabel='', stacked=True)

# 设置图例的位置，将其放置在图片的右侧
ax.legend(loc='upper left', bbox_to_anchor=(1, 1))

# 显示图形
plt.tight_layout()  # 自动调整布局以避免遮挡

plt.show()
plt.savefig("/mnt/data/wangyuliang/scanpy_ratio_Treg_rfs_ratio_002.pdf",bbox_inches='tight')
plt.figure(figsize=(12, 10))
sc.pl.umap(adata_new_HCC_Treg, color=["new_clusters","batch"],legend_loc='on data')
plt.savefig("/mnt/data/wangyuliang/scanpy_TREG_rfs_umap_003.pdf",bbox_inches='tight')
plt.figure(figsize=(12, 10))
sc.pl.umap(adata_new_HCC_Treg, color=["new_clusters","batch"])
plt.savefig("/mnt/data/wangyuliang/scanpy_TREG_rfs_umap_004.pdf",bbox_inches='tight')
sc.tl.rank_genes_groups(adata_new_HCC_Treg, "new_clusters", method="wilcoxon")
deg=sc.get.rank_genes_groups_df(adata_new_HCC_Treg,group=None)
deg.to_csv('/mnt/data/wangyuliang/scanpy_TREG_rfs_marker02.csv') 
