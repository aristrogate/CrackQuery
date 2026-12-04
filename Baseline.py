from pathlib import Path
from PIL import Image
import numpy as np

dataset_dir = Path(r"C:\Users\Swaroop\dev\projects\CrackQuery\dataset")
images_dir = dataset_dir/"IMAGES"
annotations_dir = dataset_dir/"ANNOTATIONS"

list_of_images = list(images_dir.glob("*.jpg"))     # Taking all the images and laying them as a list"

def feature_vector_function(img_path):          # This function takes an image path, open the image at that path
    img = Image.open(img_path)
    gr = img.convert("L")       # Convert it to gray scale, that is getting rid of the 3 channels and only 1 value per pixel
    gr_ar = np.array(gr)        # Convert the grayscaled image into a numpy array
    fv = gr_ar.flatten()        # Flattening this numpy array as a feature vector
    return fv                   

vectors = []        # Empty list that will contain the feature vectors in the future

for path in list_of_images:
    vectors.append(feature_vector_function(path))       

    
features = np.array(vectors)        # Convert the list into a numpy array
features = features.astype(np.float32)

query = features[0]     # Takes one of the features as a query

diff = features - query         # Find difference betweene each feature and query 

# Now we will do the good old distance formula :)

diff_squared = diff**2
diff_squared_sum = np.sum(diff_squared, axis=1)
distance = np.sqrt(diff_squared_sum)

order = np.argsort(distance)        # This stores the indices of the closest neighbours from the query we got using distance formula

# I find that 472th image is closest to the query image 

for k in order[:5]:
    print(k, list_of_images[k].name, features[k].mean())
    
# This model only looks at the mean brightness and hence even the different defects are counted as similar to the query 
# So this model definietly sucks 