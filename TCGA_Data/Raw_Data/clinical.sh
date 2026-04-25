src="/data1/TumorGroup/DATA/public_database/TCGA/clinical"
dst="/export/home/bs2021/haocheng/Data/3DReconstruction/Raw_Data/TCGA_clinical"

mkdir -p "$dst"

# 复制所有 gdac.broadinstitute.org_*.Merge_Clinical.Level_1.2016071500.0.0 目录/文件
cp -rv "$src"/gdac.broadinstitute.org_*.Merge_Clinical.Level_1.2016071500.0.0 "$dst"/

# 复制所有 data*.clinical.csv
cp -v "$src"/data*.clinical.csv "$dst"/