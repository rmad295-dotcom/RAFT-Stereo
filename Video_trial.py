import sys

from networkx import radius
sys.path.append('core')

import argparse
import glob
import numpy as np
import torch
from tqdm import tqdm
from pathlib import Path
from core.raft_stereo import RAFTStereo
from core.utils.utils import InputPadder
from PIL import Image
from matplotlib import pyplot as plt
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
from scipy.spatial.transform import Rotation  as R
import re
import time
import shutil
import math
from pynput import keyboard
DEVICE = 'cuda'



def Mode(choice,vis,pcd):
   if choice =="tensor" :
       print("tensor")
   else :
    vis.create_window(width=1920,height=1080)
    pcd.points = o3d.utility.Vector3dVector(np.random.rand(500, 3)) # initial values 
    vis.add_geometry(pcd)  # adds the point to be changed later 
    grid=np.random.rand(1920,1080)  
    map_3D(10,10,250,20,250,grid,vis,pcd)  
    vis.reset_view_point(True)
    ctr = vis.get_view_control()
    ctr.set_front([ 0.32409266602784592, 0.54884662226404624, -0.77053963496780009])
    ctr.set_lookat([-14.533711109183692, -12.221605356947153, 27.783942222595215])
    ctr.set_up([0.028348084328648798, -0.81977062422281888, -0.57198995600991631 ])
    ctr.set_zoom(0.4)
 
def load_Calibration(file_text):
    with open(file_text, "r", encoding="utf-8") as file:
        text=file.readline()
        Cam0 = [float(num) for num in re.findall(r'-?\d+(?:\.\d+)?', text)]
        text=file.readline()
        Cam1 = [float(num) for num in re.findall(r'-?\d+(?:\.\d+)?', text)]
        text=file.readline()
        text=file.readline()
        baseline= [float(num) for num in re.findall(r'-?\d+(?:\.\d+)?', text)]

    return Cam0[1],Cam0[3],Cam0[6],Cam1[3],Cam1[6],baseline[0]
        
def load_Calibration_scanner(file_text):
    with open(file_text, "r", encoding="utf-8") as file:
        text=file.readline()
        Cam0 = [float(num) for num in re.findall(r'-?\d+(?:\.\d+)?', text)]
        text=file.readline()
        Cam1 = [float(num) for num in re.findall(r'-?\d+(?:\.\d+)?', text)]
        text=file.readline()
        text=file.readline()
        baseline= [float(num) for num in re.findall(r'-?\d+(?:\.\d+)?', text)]
        text=file.readline()
        shots= [float(num) for num in re.findall(r'-?\d+(?:\.\d+)?', text)]
        text=file.readline()
        displacement= [float(num) for num in re.findall(r'-?\d+(?:\.\d+)?', text)]
        text=file.readline()
        pitch = [float(num) for num in re.findall(r'-?\d+(?:\.\d+)?', text)]
    return Cam0[1],Cam0[3],Cam0[6],Cam1[3],Cam1[6],baseline[0],shots[0],displacement[0],pitch[0]

#Creates a point cloud of of the photo black and white
def map_3D(focal_length, base_line, C0x,C1x, Cy, flow_up,vis,pcd):
    
    if isinstance(flow_up, torch.Tensor):
      flow_up = flow_up.detach().cpu().numpy()

    rows,col=flow_up.shape
    coordinates=np.zeros((3,rows,col))
    disparity=(-flow_up-C0x+C1x)
    disparity=np.where(abs(disparity)<0.001,0.001,disparity)
    coordinates[2]=focal_length*base_line/abs(disparity)
    yindex,xindex=np.indices(flow_up.shape)
    coordinates[0]=(xindex-C0x)*coordinates[2]/focal_length
    coordinates[1]=(yindex-Cy)*coordinates[2]/focal_length

    pointcloud=coordinates.transpose(1, 2, 0).reshape(-1, 3).astype(np.float64)

    pcd.points = o3d.utility.Vector3dVector(pointcloud)

    vis.update_geometry(pcd)
    vis.poll_events()
    vis.update_renderer()
#Creates a point cloud of of the photo with colour 
# first 5 inputs are dtermined by calibration 
def map_3D_colour(focal_length, base_line, C0x,C1x, Cy, flow_up,vis,pcd,image):
    
  if isinstance(flow_up, torch.Tensor):
    flow_up = flow_up.detach().cpu().numpy()


    disparity=(-flow_up-C0x+C1x)  
    disparity=np.where(abs(disparity)<0.001,0.001,disparity) # clamping the value 
  
    Z=focal_length*base_line/abs(disparity)  # depth 
  
    yindex,xindex=np.indices(flow_up.shape)
    X=(xindex-C0x)*Z/focal_length # X distance 
    Y=(yindex-Cy)*Z/focal_length # Y distance 


   
    #Color field 
    pointcloud=np.column_stack((X.ravel(), Y.ravel(), Z.ravel())).astype(np.float64)
    colours=image.reshape(-1,3).astype(np.float64)/255

    # filtering of point cloud 
    # temp_pcd   = o3d.geometry.PointCloud()
    # temp_pcd.points = o3d.utility.Vector3dVector(pointcloud)
    # temp_pcd.colors = o3d.utility.Vector3dVector(colours) # add coloured points 
    # clean_pcd,_= temp_pcd.remove_radius_outlier(nb_points=8, radius=0.05)
    # clean_pcd,_= clean_pcd.remove_statistical_outlier(nb_neighbors=10, std_ratio=2.0)


    pcd.points = o3d.utility.Vector3dVector(pointcloud)
    pcd.colors = o3d.utility.Vector3dVector(colours) # add coloured points 
    # pcd.points = clean_pcd.points
    # pcd.colors = clean_pcd.colors

    #updates the point cloud 
    vis.update_geometry(pcd) 
    vis.poll_events()
    vis.update_renderer()

def map_3D_colour_tensor(focal_length, base_line, C0x,C1x, Cy, flow_up,vis,image):
    
    device = flow_up.device
    rows, cols = flow_up.shape


    disparity = torch.clamp(torch.abs(-flow_up - C0x + C1x), min=0.1)
    Z = (focal_length * base_line) / abs(disparity)



    y_idx, x_idx = torch.meshgrid(
    torch.arange(rows, device=device, dtype=flow_up.dtype),
    torch.arange(cols, device=device, dtype=flow_up.dtype),
    indexing="ij",)

    X = (x_idx - C0x) * Z / focal_length
    Y = (y_idx - Cy) * Z / focal_length
    
    #Color field 
    pointcloud = torch.stack((X, Y, Z), dim=-1).reshape(-1,3).contiguous()

    img_torch = image.to(device=device, dtype=torch.float32)
    colors_torch = (img_torch.reshape(-1,3)/ 255.0).contiguous()
 
    cpu_pcd = o3d.t.geometry.PointCloud(o3d.core.Device("CPU:0"))
    cpu_pcd.point.positions = o3d.core.Tensor(pointcloud.cpu().numpy())
    cpu_pcd.point.colors = o3d.core.Tensor(colors_torch.cpu().numpy())

    
    
    # clean_pcd, _ = cpu_pcd.remove_statistical_outliers(
    #     nb_neighbors=10, std_ratio=2.0
    # )
    # clean_pcd, _ = cpu_pcd.remove_radius_outliers(
    #     nb_points=8, search_radius=0.05
    # )
 
    #updates the point cloud 
    vis.remove_geometry("pcd")
    vis.add_geometry("pcd", cpu_pcd)
    vis.post_redraw()
    if not app.instance.run_one_tick():
     
     return False
    
    return True

def map_3D_colour_tensor_3D_Scanner(focal_length, base_line, C0x,C1x, Cy, flow_up,image,displacement,angle,CU_pcd):
    ## INITILISATION---------------------------##
    device = flow_up.device
    rows, cols = flow_up.shape
    angle_tensor=torch.tensor(angle)
    ##-----------------------------------------##


    ## X_Y_Z_CALCULATIONS--------------------------------------------------------------##
    disparity = torch.clamp(torch.abs(-flow_up - C0x + C1x), min=0.1)
    #Z_in = (focal_length * base_line) / abs(disparity)
    Z= (focal_length * base_line) / abs(disparity)
    y_idx, x_idx = torch.meshgrid(
    torch.arange(rows, device=device, dtype=flow_up.dtype),
    torch.arange(cols, device=device, dtype=flow_up.dtype),
    indexing="ij",)

    X =(x_idx - C0x) * Z/ focal_length-base_line/2
    Y = (y_idx-Cy) * Z/ focal_length
    #Z = -X_in*torch.sin(angle_tensor)+Z_in*torch.cos(angle_tensor)+displacement*(1-torch.cos(angle_tensor))
    #X = X_in*torch.cos(angle_tensor)+Z_in*torch.sin(angle_tensor)-displacement*torch.sin(angle_tensor)
    ##-----------------------------------------------------------------------------------##


    ## Color field----------------------------------------------------- ##
    pointcloud = torch.stack((X, Y, Z), dim=-1).reshape(-1,3).contiguous()
    img_torch = image.to(device=device, dtype=torch.float32)
    colors_torch = (img_torch.reshape(-1,3)/ 255.0).contiguous()


    cpu_pcd = o3d.t.geometry.PointCloud(o3d.core.Device("CPU:0"))
    cpu_pcd.point.positions = o3d.core.Tensor(pointcloud.cpu().numpy())
    cpu_pcd.point.colors = o3d.core.Tensor(colors_torch.cpu().numpy())
    ##-----------------------------------------------------------------
    

    ## filter----------------------------------------------------------
    clean_pcd, _ = cpu_pcd.remove_statistical_outliers(
        nb_neighbors=5, std_ratio=1.0
    )
    clean_pcd, _ = clean_pcd.remove_radius_outliers(
         nb_points=100, search_radius=0.05
    )
    ##-----------------------------------------------------------------
  
    CU_pcd.ICP_against(clean_pcd)
    CU_pcd.Draw_ICP()
      #pcd.estimate_normals(max_nn=30, radius=0.05) 
      #Show_normals(pcd)
    
    # estimation of pointcloud 
    
    #updates the point cloud 

def RGB_image_tensor(image):
    
 RGB_matrix = image[0].permute(1, 2, 0)

 if RGB_matrix.dtype != np.uint8:
    RGB_matrix = (RGB_matrix).clip(0,255).to(torch.float32)

 return  RGB_matrix.contiguous()

def preprocess_point_cloud(pcd, voxel_size):
    print(":: Downsample with a voxel size %.3f." % voxel_size)
    pcd_down = pcd.voxel_down_sample(voxel_size)

    radius_normal = voxel_size * 2
    print(":: Estimate normal with search radius %.3f." % radius_normal)
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))

    radius_feature = voxel_size * 5
    print(":: Compute FPFH feature with search radius %.3f." % radius_feature)
    pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100))
    return pcd_down, pcd_fpfh

def execute_fast_global_registration(source_down, target_down, source_fpfh,
                                     target_fpfh, voxel_size):
    distance_threshold = voxel_size * 0.5
    print(":: Apply fast global registration with distance threshold %.3f" \
            % distance_threshold)
    result = o3d.pipelines.registration.registration_fgr_based_on_feature_matching(
        source_down, target_down, source_fpfh, target_fpfh,
        o3d.pipelines.registration.FastGlobalRegistrationOption(
            maximum_correspondence_distance=distance_threshold))
    return result

def Gloabl_initilisation(new_pcd,old_pcd):


  voxel_size = 0.05
  new_pcd_down,new_pcd_FPFH = preprocess_point_cloud(new_pcd.to_legacy(),voxel_size)
  old_pcd_down,old_pcd_FPFH = preprocess_point_cloud(old_pcd.to_legacy(),voxel_size)

  result =  execute_fast_global_registration(new_pcd_down, old_pcd_down, new_pcd_FPFH,old_pcd_FPFH,voxel_size)

  return result
  
def Local_ICP(new_pcd,old_pcd,intial):


  # INITIAL_VARIABLES-----------------------------------------------------------#
  voxel_sizes = o3d.utility.DoubleVector([0.1,0.05, 0.025])
  criteria_list = [
    o3d.t.pipelines.registration.ICPConvergenceCriteria(relative_fitness=0.0001,
                                relative_rmse=0.0001,
                                max_iteration=100),
    o3d.t.pipelines.registration.ICPConvergenceCriteria(0.00001, 0.00001, 15),
    o3d.t.pipelines.registration.ICPConvergenceCriteria(0.000001, 0.000001, 10)
 ]

  
  max_correspondence_distances = o3d.utility.DoubleVector([0.3, 0.14, 0.07])
  #------------------------------------------------------------------------------#


  # PREVIOUS_TRANSFORM-----------------------------------------------------------#
  if isinstance(intial,o3d.t.pipelines.registration.RegistrationResult):
   print(intial)
   init_source_to_target = intial.transformation
  else:
   init_source_to_target = o3d.core.Tensor.eye(4, o3d.core.Dtype.Float32)
  #------------------------------------------------------------------------------#


  sigma =0.1
  Robust_kenrel=o3d.t.pipelines.registration.robust_kernel.RobustKernel(
  o3d.t.pipelines.registration.robust_kernel.RobustKernelMethod.TukeyLoss, sigma)
  estimation = o3d.t.pipelines.registration.TransformationEstimationForColoredICP(Robust_kenrel)
  callback_after_iteration = lambda loss_log_map : print("Iteration Index: {}, Scale Index: {}, Scale Iteration Index: {}, Fitness: {}, Inlier RMSE: {},".format(
    loss_log_map["iteration_index"].item(),
    loss_log_map["scale_index"].item(),
    loss_log_map["scale_iteration_index"].item(),
    loss_log_map["fitness"].item(),
    loss_log_map["inlier_rmse"].item()))
  
  registration_ms_icp = o3d.t.pipelines.registration.multi_scale_icp(new_pcd, old_pcd, voxel_sizes,
                                           criteria_list,
                                           max_correspondence_distances,
                                           init_source_to_target, estimation,
                                           callback_after_iteration)
  return registration_ms_icp

#handles getting the rgb values of the image 
def RGB_image(image):
    
 RGB_matrix = image[0].permute(1, 2, 0).cpu().numpy()
 if RGB_matrix.dtype != np.uint8:
    RGB_matrix = (RGB_matrix).clip(0,255).astype(np.float64)

 RGB_matrix = np.ascontiguousarray(RGB_matrix)
 return  RGB_matrix   

def load_image(imfile):
    img = np.array(Image.open(imfile)).astype(np.uint8)
    img = torch.from_numpy(img).permute(2, 0, 1).float()
    return img[None].to(DEVICE)

def demo(args,vis):
    model = torch.nn.DataParallel(RAFTStereo(args), device_ids=[0])
    model.load_state_dict(torch.load(args.restore_ckpt))

    model = model.module
    model.to(DEVICE)
    model.eval()

    output_directory = Path(args.output_directory)
    output_directory.mkdir(exist_ok=True)
    initial =True
    with torch.no_grad():
        left_images = sorted(glob.glob(args.left_imgs, recursive=True))
        right_images = sorted(glob.glob(args.right_imgs, recursive=True))
        text =  sorted(glob.glob(args.text, recursive=True))
        print(f"Found {len(left_images)} images. Saving files to {output_directory}/")
        for (imfile1, imfile2,values) in tqdm(list(zip(left_images, right_images,text))):

            image1 = load_image(imfile1)
            image2 = load_image(imfile2)

            if args.mode == "tensor":
             rgb=RGB_image_tensor(image1)
            else :
             rgb=RGB_image(image1)

            focal_length,C0x,Cy,C1x,_,baseline=load_Calibration(values)
            baseline=baseline/1000

            padder = InputPadder(image1.shape, divis_by=32)
            image1, image2 = padder.pad(image1, image2)

            _, flow_up = model(image1, image2, iters=args.valid_iters, test_mode=True)
            flow_up = padder.unpad(flow_up).squeeze()
                  
            #if(len(text)):
            #  #map_3D(1,1,1,1,1,flow_up,vis,pcd)
            if args.mode == "tensor":
             map_3D_colour_tensor(focal_length,baseline,C0x,C1x,Cy,flow_up,vis,rgb)
            

             if initial:
               initial =False
               center = np.array([0.0,
                    0.0,
                    0.0], dtype=np.float32)
               eye = -np.array([-6.146026611328125,
		                           -4.8294520378112793,
		                            15.079982757568359], dtype=np.float32)
               up = np.array([-0.040617041289806366,
                              -0.9466407299041748,
                              -0.31972113251686096], dtype=np.float32)
               vis.scene.camera.look_at(center, eye, up)
               bounds = vis.scene.bounding_box
               extent = np.linalg.norm(bounds.get_extent())
               aspect = vis.size.width / max(1, vis.size.height)
               vis.scene.camera.set_projection(
               60.0, aspect, 0.1, max(10000.0, extent * 10.0),
               o3d.visualization.rendering.Camera.FovType.Vertical)


            else:
             map_3D_colour(focal_length,baseline,C0x,C1x,Cy,flow_up,vis,pcd,rgb)
               
            # file_stem = Path(imfile1).parent.name   # one folder per scene (Middlebury layout)
            # if args.save_numpy:
            #     np.save(output_directory / f"{file_stem}.npy", flow_up.cpu().numpy().squeeze())
            # plt.imsave(output_directory / f"{file_stem}.png", -flow_up.cpu().numpy().squeeze(), cmap='jet')

def Video(args,vis):
    model = torch.nn.DataParallel(RAFTStereo(args), device_ids=[0])
    model.load_state_dict(torch.load(args.restore_ckpt))

    model = model.module
    model.to(DEVICE)
    model.eval()
    
    output_directory = Path(args.output_directory)
    output_directory.mkdir(exist_ok=True)
    initial =True
    with torch.no_grad():
     while(initial or len(text) != 0):
  
      Move_images(10)
      left_images = sorted(glob.glob(args.left_imgs, recursive=True))
      right_images = sorted(glob.glob(args.right_imgs, recursive=True))
      text =  sorted(glob.glob(args.text, recursive=True))
      print(f"Found {len(left_images)} images. Saving files to {output_directory}/")
       
      for (imfile1, imfile2,values) in tqdm(list(zip(left_images, right_images,text))):

        image1 = load_image(imfile1)
        image2 = load_image(imfile2)

        if args.mode == "tensor":
          rgb=RGB_image_tensor(image1)
        else :
          rgb=RGB_image(image1)

        focal_length,C0x,Cy,C1x,_,baseline=load_Calibration(values)
        baseline=baseline/1000

        padder = InputPadder(image1.shape, divis_by=32)
        image1, image2 = padder.pad(image1, image2)

        _, flow_up = model(image1, image2, iters=args.valid_iters, test_mode=True)
        flow_up = padder.unpad(flow_up).squeeze()
                  
        if(len(text)):
          if args.mode == "tensor":
            map_3D_colour_tensor(focal_length,baseline,C0x,C1x,Cy,flow_up,vis,rgb)
            if initial:
              initial =False
              center = np.array([0.0,
                                  0.0,
                                  0.0], dtype=np.float32)
              eye = -np.array([-6.146026611328125,
		                       -4.8294520378112793,
	                        	15.079982757568359], dtype=np.float32)
              up = np.array([-0.040617041289806366,
                              -0.9466407299041748,
                              -0.31972113251686096], dtype=np.float32)
               
              vis.scene.camera.look_at(center, eye, up)
              bounds = vis.scene.bounding_box
              extent = np.linalg.norm(bounds.get_extent())
              aspect = vis.size.width / max(1, vis.size.height)
              vis.scene.camera.set_projection(
              60.0, aspect, 0.1, max(10000.0, extent * 10.0),
              o3d.visualization.rendering.Camera.FovType.Vertical)


          else:
           map_3D_colour(focal_length,baseline,C0x,C1x,Cy,flow_up,vis,pcd,rgb)
               
            # file_stem = Path(imfile1).parent.name   # one folder per scene (Middlebury layout)
            # if args.save_numpy:
            #     np.save(output_directory / f"{file_stem}.npy", flow_up.cpu().numpy().squeeze())
            # plt.imsave(output_directory / f"{file_stem}.png", -flow_up.cpu().numpy().squeeze(), cmap='jet')
      Remove_images()

def Three_D_scanner(args,vis, Cu_pcd):


    # MODEL_SETUP -------------------------------------------------------------------##
    model = torch.nn.DataParallel(RAFTStereo(args), device_ids=[0])
    model.load_state_dict(torch.load(args.restore_ckpt))

    model = model.module
    model.to(DEVICE)
    model.eval()
    
    output_directory = Path(args.output_directory)
    output_directory.mkdir(exist_ok=True)
    initial =True


    with torch.no_grad():

    # FILE_GRAB --------------------------------------------------------------------##
      left_images = sorted(glob.glob(args.left_imgs, recursive=True))
      right_images = sorted(glob.glob(args.right_imgs, recursive=True))
      text =  sorted(glob.glob(args.text, recursive=True))
      print(f"Found {len(left_images)} images. Saving files to {output_directory}/")
    #--------------------------------------------------------------------------------##
      angle= 0

    
      for (imfile1, imfile2,values) in tqdm(list(zip(left_images, right_images,text))):

      # POINT_CLOUD_SETUP------------------------------------------------------------------
        image1 = load_image(imfile1)
        image2 = load_image(imfile2)

      # handler for tensor and non-tensor od3 objects 
        if args.mode == "tensor": 
          rgb=RGB_image_tensor(image1)
        else :
          rgb=RGB_image(image1)
 
        focal_length,C0x,Cy,C1x,_,baseline,shots,displacement,_=load_Calibration_scanner(values)
        baseline=baseline/1000

        padder = InputPadder(image1.shape, divis_by=32)
        image1, image2 = padder.pad(image1, image2)

        _, flow_up = model(image1, image2, iters=args.valid_iters, test_mode=True)
        flow_up = padder.unpad(flow_up).squeeze()
        #---------------------------------------------------------------------------------------

       
        if(len(text)):
          if args.mode == "tensor":
            # CAMERA_VIEW SET_UP------------------------------------------##
            if initial:
              initial =False
              center = np.array([0.0,
                                  0.0,
                                  0], dtype=np.float32)
              eye = np.array([0,
		                       -1,
	                        	1], dtype=np.float32)
              up = np.array([0,
                              1,
                              0], dtype=np.float32)
               
              vis.scene.camera.look_at(center, eye, up)
              bounds = vis.scene.bounding_box
              extent = np.linalg.norm(bounds.get_extent())
              aspect = vis.size.width / max(1, vis.size.height)
              vis.scene.camera.set_projection(
              60.0, aspect, 0.1, max(10000.0, extent * 10.0),
              o3d.visualization.rendering.Camera.FovType.Vertical)
            #---------------------------------------------------------------##


            # POINT_CLOUD_CREATION--------------------------------------------------------------------------------------------##
            map_3D_colour_tensor_3D_Scanner(focal_length,baseline,C0x,C1x,Cy,flow_up,rgb,displacement,angle,Cu_pcd)
          else:
            map_3D_colour(focal_length,baseline,C0x,C1x,Cy,flow_up,vis,pcd,rgb)
            #------------------------------------------------------------------------------------------------------------------##
          
            # file_stem = Path(imfile1).parent.name   # one folder per scene (Middlebury layout)
            # if args.save_numpy:
            #     np.save(output_directory / f"{file_stem}.npy", flow_up.cpu().numpy().squeeze())
            # plt.imsave(output_directory / f"{file_stem}.png", -flow_up.cpu().numpy().squeeze(), cmap='jet')
          angle+=math.pi*2/shots

def Move_images(batch):
  destination = Path(r"C:\Users\rosha\Stereo vision\RAFT-Stereo\datasets\test_images_test")
  folder = Path(r"C:\Users\rosha\Stereo vision\RAFT-Stereo\datasets\test_images")

  destination.mkdir(parents=True, exist_ok=True)
  a=0
  for item in sorted(folder.iterdir()):
    a=a+1
    shutil.move(str(item), str(destination / item.name))
    if a>=batch : 
     break

def Remove_images():
  folder = Path(r"C:\Users\rosha\Stereo vision\RAFT-Stereo\datasets\test_images_test")

  for item in folder.iterdir():
    if item.is_dir():
     shutil.rmtree(item)
  
def Sort_PCD(pcd,pcd_1,clean_pcd,intial):

  if pcd.is_empty():
    Set_PCD(pcd,clean_pcd)

  if pcd_1.is_empty():
    Set_PCD(pcd_1,clean_pcd)
  else:
      pcd_1.estimate_normals(max_nn=30, radius=0.05) 
      pcd_1.orient_normals_consistent_tangent_plane(100)

      result=Local_ICP(clean_pcd,pcd_1,intial)
      clean_pcd.transform(result.transformation)
     
      
      filtered_pcd = filter(pcd_1,clean_pcd,1.5)
      Set_PCD(pcd,filtered_pcd)
      pcd_1.point.positions = filtered_pcd.point.positions
      pcd_1.point.colors = filtered_pcd.point.colors
      



      return result

def Set_PCD(pcd,pcd_1):
  if pcd.is_empty():
   pcd.point.positions = pcd_1.point.positions
   pcd.point.colors = pcd_1.point.colors

   if "normals" in pcd_1.point:
     pcd.point.normals= pcd_1.point.normals

  else:
   pcd.point.positions=o3d.core.concatenate((pcd.point.positions,pcd_1.point.positions),axis=0)
   pcd.point.colors=o3d.core.concatenate((pcd.point.colors,pcd_1.point.colors),axis=0)

   if "normals" in pcd_1.point:
     pcd.point.normals=o3d.core.concatenate((pcd.point.normals,pcd_1.point.normals),axis=0)

def Clean_set(pcd,pcd_1):
   
   pcd.point.positions = pcd_1.point.positions
   pcd.point.colors = pcd_1.point.colors

   if "normals" in pcd_1.point:
     pcd.point.normals= pcd_1.point.normals

def filter(old_pcd,new_pcd,radius):


 position_pcd =old_pcd.point.positions
 position_pcd_1 =new_pcd.point.positions

 
 nns = o3d.core.nns.NearestNeighborSearch(position_pcd_1)
 nns.knn_index()
 _,distances = nns.knn_search(position_pcd,knn=1)

 threshold =0.1

 mask_filter =distances[:,0]< threshold**2 

 filter_pcd = old_pcd.select_by_mask(mask_filter) 
 center = filter_pcd.get_center()

 dist_sqr = ((position_pcd_1 - center)*(position_pcd_1 - center)).sum(dim=1)
 mask_pcd = dist_sqr < radius**2

 pcd_output = new_pcd.select_by_mask(mask_pcd)
 return pcd_output

def on_press(key):
  global space_pressed
  if key == keyboard.Key.space:
    space_pressed = True
    return False
  try:
   if key.char == 'q':
    print("Quitting...")
    return False
  except AttributeError:
     pass  # Special keys (like Shift or Ctrl) don't have .char

def on_release(key):
  global space_pressed
  if key == keyboard.Key.space:
      space_pressed = False
  return False  # Returning False stops the listener

##Variables FOR WHOLE_PCD-------------------------------------------------------------##
COMPARE_PCD=1
DEBUG=True
MODE =1 # allows for different debugging modes to be selected
space_pressed = False

class Whole_PCD :
   
  def __init__(self,vis):
    self.tail=0
    self.head=0
    self.pcd_list=[]
    self.pcd_total=o3d.t.geometry.PointCloud(o3d.core.Device("CPU:0"))
    self.vis=vis
    self.Turn_table=Turn_table(vis)
    self.previous_transformation=o3d.core.Tensor.eye(4, o3d.core.Dtype.Float32)
    self.Debug=Debugging_Mode(vis)

    for i in range(COMPARE_PCD):
     temp_pcd=o3d.t.geometry.PointCloud(o3d.core.Device("CPU:0"))
     temp_pcd.point.positions = o3d.core.Tensor.empty((0, 3), dtype=o3d.core.Dtype.Float32)
     temp_pcd.point.normals = o3d.core.Tensor.empty((0, 3), dtype=o3d.core.Dtype.Float32)
     temp_pcd.point.colors = o3d.core.Tensor.empty((0, 3), dtype=o3d.core.Dtype.Float32)
     self.pcd_list.append(temp_pcd)

  def add_pcd(self, new_pcd):
      
    if not self.pcd_list[self.tail].is_empty():
    
     Set_PCD(self.pcd_total,self.pcd_list[self.tail])
     self.head=(self.head + 1) % (COMPARE_PCD)
    


    self.pcd_list[self.tail].point.positions = new_pcd.point.positions
    self.pcd_list[self.tail].point.normals = new_pcd.point.normals
    self.pcd_list[self.tail].point.colors = new_pcd.point.colors

    self.tail=(self.tail+1)%(COMPARE_PCD)
    
  def ICP_against(self,new_pcd):
   Total_Combined_PCD=o3d.t.geometry.PointCloud(o3d.core.Device("CPU:0"))
   for i in range(COMPARE_PCD):
    index =(self.head+i)%(COMPARE_PCD)
    if not self.pcd_list[index].is_empty():
     Set_PCD(Total_Combined_PCD,self.pcd_list[index])
    
    # Filtering of the point cloud to remove outliers and noise-----------#

    #---------------------------------------------------------------------#
    new_pcd.estimate_normals(max_nn=30, radius=0.05)
    new_pcd.orient_normals_towards_camera_location(o3d.core.Tensor([0.0, 0.0, 0.0]))



   if not Total_Combined_PCD.is_empty():
    result=Local_ICP(new_pcd,Total_Combined_PCD,self.previous_transformation)
    if DEBUG:
     self.Debug.Handler(MODE,Total_Combined_PCD,new_pcd,result.transformation)

    transformed_pcd = new_pcd.transform(result.transformation)
    self.add_pcd(transformed_pcd)
    self.previous_transformation=result.transformation
   else:
    self.add_pcd(new_pcd)

  def Intial_posistion():
    print("cool")

  def orenitate_pointcloud(pcd):
    print("oreinate point cloud to be use for previous_transformations")
  
  def Draw_ICP(self):
    Total_Combined_PCD=o3d.t.geometry.PointCloud(o3d.core.Device("CPU:0"))
    for i in range(COMPARE_PCD):

      if not self.pcd_list[i].is_empty():
       Set_PCD(Total_Combined_PCD,self.pcd_list[i])


    if not self.pcd_total.is_empty():
     Set_PCD(Total_Combined_PCD,self.pcd_total)
     
    self.vis.remove_geometry("pcd")
    self.vis.add_geometry("pcd", Total_Combined_PCD)
    self.vis.post_redraw()
    if not app.instance.run_one_tick():
     
     return False
    
    return True

class Debugging_Mode:
  def __init__(self,vis):
      self.vis=vis
  
  def Handler(self,input,old_pcd,new_pcd,transformation):

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    match input:

      case 0:
        self.Show_untransformed_pcd(new_pcd) # shows the orginal_untransformed point clouds
      case 1:
        self.Show_point_overlap(old_pcd,new_pcd,transformation) # show transformed points of overlapping points of the old and new point cloud 
      case 2:
        self.Show_normals(old_pcd) # shows normals of the point clouds 
 
  def Show_untransformed_pcd(self,pcd):
    global space_pressed
    temp_pcd=pcd.clone()


    self.vis.remove_geometry("temp")
    self.vis.add_geometry("temp", temp_pcd)

    while not space_pressed:
      self.vis.post_redraw()
      app.instance.run_one_tick()

      
    space_pressed = False
    self.vis.remove_geometry("temp")

  def Show_point_overlap(self,old_pcd,new_pcd,transformation):
    global space_pressed
    temp_new_pcd=new_pcd.clone()
    position_pcd =old_pcd.point.positions
    position_pcd_1 =(temp_new_pcd.transform(transformation)).point.positions

 
    nns = o3d.core.nns.NearestNeighborSearch(position_pcd_1)
    nns.knn_index()
    _,distances = nns.knn_search(position_pcd,knn=1)

    threshold =0.001

    mask_filter =distances[:,0]< threshold

    overlap_pcd = old_pcd.select_by_mask(mask_filter) 

    self.vis.remove_geometry("overlap")
    self.vis.add_geometry("overlap", overlap_pcd)
    self.vis.post_redraw()

    while not space_pressed:
      self.vis.post_redraw()
      app.instance.run_one_tick()
      

    space_pressed = False
    self.vis.remove_geometry("overlap")
    
  def Show_normals(self,pcd):
    global space_pressed

    point_start=pcd.point.positions
    point_end =pcd.point.positions+0.02*pcd.point.normals
    points_normal= o3d.core.concatenate((point_start,point_end),axis=0) 

    rows,_ =point_start.shape 

    
    y_index=o3d.core.Tensor([list(range(rows))],device=o3d.core.Device("CPU:0"))
    y_index =y_index.T()

    
    if Normals.is_empty():
    
     lines=o3d.core.concatenate((y_index,(y_index+rows)),axis=1)
     Normals.point.positions = points_normal
     Normals.line.indices = lines
    else :
     Normal_row,_=Normals.point.positions.shape
     print(Normal_row)
     lines=o3d.core.concatenate((y_index+Normal_row,(y_index+rows+Normal_row)),axis=1)
     Normals.point.positions = o3d.core.concatenate((Normals.point.positions,points_normal),axis=0)
     Normals.line.indices = o3d.core.concatenate((Normals.line.indices,lines),axis=0)

    self.vis.remove_geometry("lines")
    self.vis.add_geometry("lines",Normals.to_legacy())

    while not space_pressed:
      self.vis.post_redraw()
      app.instance.run_one_tick()
      
    space_pressed = False
    self.vis.remove_geometry("lines")
  
class Turn_table:

  def __init__(self,vis):
    self.normal =[0,0,0]
    self.vis=vis

  def update_normal(self,old_pcd,new_pcd):
      if old_pcd.is_empty():
        return

  def update_centre(self,pcd):
     print("update the posisition of the centre of the pointcloud")
##Update them in batches an than show them on the open3d model so that 


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--restore_ckpt', help="restore checkpoint", required=True)
    parser.add_argument('--save_numpy', action='store_true', help='save output as numpy arrays')
    parser.add_argument('-l', '--left_imgs', help="path to all first (left) frames", default="datasets/Middlebury/MiddEval3/testH/*/im0.png")
    parser.add_argument('-r', '--right_imgs', help="path to all second (right) frames", default="datasets/Middlebury/MiddEval3/testH/*/im1.png")
    parser.add_argument('--output_directory', help="directory to save output", default="demo_output")
    parser.add_argument('--mixed_precision', action='store_true', help='use mixed precision')
    parser.add_argument('--valid_iters', type=int, default=32, help='number of flow-field updates during forward pass')
    parser.add_argument('-t', '--text', help="calibration_text", default="none")
    parser.add_argument('-m', '--mode', help="mode for calculation", default="colour")
    # Architecture choices
    parser.add_argument('--hidden_dims', nargs='+', type=int, default=[128]*3, help="hidden state and context dimensions")
    parser.add_argument('--corr_implementation', choices=["reg", "alt", "reg_cuda", "reg_gather"], default="reg", help="correlation volume implementation")
    parser.add_argument('--shared_backbone', action='store_true', help="use a single backbone for the context and feature encoders")
    parser.add_argument('--corr_levels', type=int, default=4, help="number of levels in the correlation pyramid")
    parser.add_argument('--corr_radius', type=int, default=4, help="width of the correlation pyramid")
    parser.add_argument('--n_downsample', type=int, default=2, help="resolution of the disparity field (1/2^K)")
    parser.add_argument('--context_norm', type=str, default="batch", choices=['group', 'batch', 'instance', 'none'], help="normalization of context encoder")
    parser.add_argument('--slow_fast_gru', action='store_true', help="iterate the low-res GRUs more frequently")
    parser.add_argument('--n_gru_layers', type=int, default=3, help="number of hidden GRU levels")
    args = parser.parse_args()

if args.mode == "tensor":
  app = gui.Application.instance
  app.initialize()
  vis = o3d.visualization.O3DVisualizer("Tensor PointCloud Viewer", 1024, 768)
  app.add_window(vis)
  Normals = o3d.t.geometry.LineSet()
  Cu_pcd = Whole_PCD(vis)

else:  
  vis = o3d.visualization.Visualizer()
  pcd = o3d.geometry.PointCloud()


#Mode(args.mode,vis,pcd)
Three_D_scanner(args, vis, Cu_pcd)
#demo(args,vis)
#Video(args,vis)
# Keeps the image open for longer 

if args.mode == "tensor" :
 app.run()
else:
 vis.run()
   
   


