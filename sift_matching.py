import cv2
import numpy as np
import matplotlib.pyplot as plt

def sift_matching(des1, des2):
    index = np.zeros(des1.shape[0])
    for position,row1 in enumerate(des1):
        currentIndex = -1
        currentIndexWeight = float('inf')
        for tempIndex, row2 in enumerate(des2):
            diff_sum=0
            for val1, val2 in zip(row1, row2):
                diff_sum += abs(val1-val2)
            if diff_sum < currentIndexWeight:
                currentIndex = tempIndex
                currentIndexWeight = diff_sum
        #print(currentIndex)
        #print(currentIndexWeight)
        #assigning the closest matching value
        index[position] = int(currentIndex)
    return index


# main function
if __name__ == '__main__':

    # read image 1
    rgb_filename1 = 'data/000006-color.jpg'
    im1 = cv2.imread(rgb_filename1)
    width = im1.shape[1]
    
    # read image 2
    rgb_filename2 = 'data/000007-color.jpg'
    im2 = cv2.imread(rgb_filename2)
    
    # SIFT feature extractor
    sift = cv2.xfeatures2d.SIFT_create()

    # detect features on the two images
    # keypoints with the following fields: 'angle', 'class_id', 'convert', 'octave', 'overlap', 'pt', 'response', 'size'
    keypoints_1, descriptors_1 = sift.detectAndCompute(im1, None)
    keypoints_2, descriptors_2 = sift.detectAndCompute(im2, None)
    
    # SIFT matching
    index = sift_matching(descriptors_1, descriptors_2)
    
    # visualization for your debugging
    fig = plt.figure()

    # show the concatenated image
    ax = fig.add_subplot(1, 1, 1)
    im = np.concatenate((im1, im2), axis=1)
    plt.imshow(im[:, :, (2, 1, 0)])
    
    # show feature points
    ax.set_title('SIFT feature matching')
    for i in range(len(keypoints_1)):
        pt = keypoints_1[i].pt
        plt.scatter(x=pt[0], y=pt[1], c='y', s=5)    
        
    for i in range(len(keypoints_2)):
        pt = keypoints_2[i].pt
        plt.scatter(x=pt[0] + width, y=pt[1], c='y', s=5)    
        
    # draw lines to show the matching
    # subsampling by a factor of 10
    for i in range(0, len(keypoints_1), 10):
        pt1 = keypoints_1[i].pt
        matched = int(index[i])
        pt2 = keypoints_2[matched].pt
        x = [pt1[0], pt2[0] + width]
        y = [pt1[1], pt2[1]]
        plt.plot(x, y, '--', linewidth=1)
        
    plt.show()
