# import necessary packages
import os
import pandas as pd
import astropy

gc_path = "data/clusters/catalogues"
gc_files = os.listdir(gc_path)

for ii in range(len(gc_files)):
    gc_table = astropy.io.ascii.read(gc_path + "/" + gc_files[ii])
    gc = gc_table.to_pandas()

    # cut
    gc = gc[gc["memberprob"] > 0.01] # cut based on membership
    gc["name"] = gc_files[ii][:-4]   # add gc name

    if ii == 0:
        merged_gcs = gc
    else:
        merged_gcs = pd.concat([merged_gcs, gc])

# globular cluster data (Vasiliev)
merged_gcs.to_csv("data/gc_members.csv") 

# open combined data
table = pd.read_parquet("data/combined_full_table.parquet")

# merge
merged_gcs.set_index('source_id', inplace = True)
table.set_index('source_id', inplace = True)

merge = table.merge(merged_gcs, left_index = True, right_index = True, how = 'inner')
merge.to_csv("data/combined_gcs.csv")