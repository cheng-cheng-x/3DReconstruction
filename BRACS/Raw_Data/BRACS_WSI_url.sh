wget -r --no-parent --spider ftp://histoimage.na.icar.cnr.it/BRACS_WSI/ 2>&1 \
| grep '^--' \
| awk '{print $3}' \
| grep -v '/$' \
> /export/home/bs2021/haocheng/Data/3DReconstruction/BRACS/Url/urls.txt