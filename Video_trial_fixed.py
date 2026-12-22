import sys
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
import re
import time
import shutil
import math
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
    return Cam0[1],Cam0[3],Cam0[6],Cam1[3],Cam1[6],baseline[0],shots[0],displacement[0]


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


def map_3D_colour_tensor_3D_Scanner(focal_length, base_line, C0x,C1x, Cy, flow_up,image,displacement,angle,pcd,pcd_1,Transformation):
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


    ## ARTIFACT_GATING (on the GPU, before anything is copied to the CPU)-------------
    # 1. flying pixels at depth edges   2. everything outside the turntable cylinder / below the table
    tracker = Transformation
    keep = flying_pixel_mask(disparity).reshape(-1)
    if ROI_RADIUS is not None:
        axis_dir, axis_pt = tracker.roi_axis()
        if tracker.plane is None:           # find the turntable surface (needs only a coarse crop)
            coarse = keep & roi_mask(pointcloud, axis_dir, axis_pt, ROI_RADIUS * 1.5, None, height=ROI_HEIGHT * 2)
            tracker.plane = fit_turntable_plane(pointcloud[coarse].cpu().numpy(), axis_dir)
            if tracker.plane is None:
                print("No turntable plane found; cropping by radius/height only")
            axis_dir, axis_pt = tracker.roi_axis()
        keep &= roi_mask(pointcloud, axis_dir, axis_pt, ROI_RADIUS, tracker.plane)
    print(f"ROI kept {int(keep.sum())} of {keep.numel()} points")
    pointcloud = pointcloud[keep]
    colors_torch = colors_torch[keep]
    ##-----------------------------------------------------------------

    cpu_pcd = o3d.t.geometry.PointCloud(o3d.core.Device("CPU:0"))
    cpu_pcd.point.positions = o3d.core.Tensor(pointcloud.cpu().numpy())
    cpu_pcd.point.colors = o3d.core.Tensor(colors_torch.cpu().numpy())
    ##-----------------------------------------------------------------
    

    ## filter----------------------------------------------------------
    clean_pcd, _ = cpu_pcd.remove_statistical_outliers(
        nb_neighbors=10, std_ratio=2.0
    )
    clean_pcd, _ = clean_pcd.remove_radius_outliers(
         nb_points=50, search_radius=0.05
    )
    ##-----------------------------------------------------------------

    if clean_pcd.point.positions.shape[0] < 100:
        print("Too few points after ROI crop / filtering: frame skipped (check ROI_RADIUS, ROI_HEIGHT)")
        tracker.skip()
        return tracker

    # normals oriented towards the camera, so they stay consistent after the frame is transformed
    clean_pcd.estimate_normals(max_nn=30, radius=0.05)
    clean_pcd.orient_normals_towards_camera_location(o3d.core.Tensor([0.0, 0.0, 0.0]))

    next_Transform = Sort_PCD(pcd, pcd_1 ,clean_pcd,tracker)

      #pcd.estimate_normals(max_nn=30, radius=0.05) 
      #Show_normals(pcd)
    
    # estimation of pointcloud 
    
    #updates the point cloud 
    vis.remove_geometry("pcd")
    vis.add_geometry("pcd", pcd)
    vis.post_redraw()
    app.instance.run_one_tick()
    
    return next_Transform


def Show_normals(pcd):
    point_start=pcd.point.positions
    point_end =pcd.point.positions+0.4*pcd.point.normals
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

   
    

    
    vis.remove_geometry("lines")
    vis.add_geometry("lines",Normals.to_legacy())
    vis.post_redraw()
    if not app.instance.run_one_tick():
     
     return False
    
    return True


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

def Three_D_scanner(args,vis ,pcd,Transformation):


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
 
        focal_length,C0x,Cy,C1x,_,baseline,shots,displacement=load_Calibration_scanner(values)
        baseline=baseline/1000
        Transformation.configure(math.pi*2/shots, displacement)   # displacement assumed in metres like baseline/1000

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
            Transformation=map_3D_colour_tensor_3D_Scanner(focal_length,baseline,C0x,C1x,Cy,flow_up,rgb,displacement,angle,pcd,pcd_holding_1,Transformation)
          else:
            map_3D_colour(focal_length,baseline,C0x,C1x,Cy,flow_up,vis,pcd,rgb)
            #------------------------------------------------------------------------------------------------------------------##
          
            # file_stem = Path(imfile1).parent.name   # one folder per scene (Middlebury layout)
            # if args.save_numpy:
            #     np.save(output_directory / f"{file_stem}.npy", flow_up.cpu().numpy().squeeze())
            # plt.imsave(output_directory / f"{file_stem}.png", -flow_up.cpu().numpy().squeeze(), cmap='jet')
          angle+=math.pi*2/shots

    if BUILD_MESH and not pcd.is_empty():
      o3d.io.write_point_cloud(str(output_directory / "scan_cloud.ply"), pcd.to_legacy())
      mesh = Reconstruct_surface(pcd)
      
      o3d.io.write_triangle_mesh(str(output_directory / "scan_mesh.ply"), mesh)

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

# =====================================================================================
# TURNTABLE ALIGNMENT TOOLS
# Units follow the point cloud (metres, since baseline/1000). Set ROI_RADIUS / ROI_HEIGHT first.
# =====================================================================================
ROI_RADIUS      = 2  # max distance of an object point from the turntable axis (None = no crop)
ROI_HEIGHT      = 3    # max height of the object above the turntable surface
PLANE_MARGIN    = 0.004   # points closer than this to the turntable plane are dropped
EDGE_DISP_PX    = 2.0     # flying-pixel gate: local disparity range (px) ...
EDGE_DISP_REL   = 0.03    # ... or this fraction of the disparity, whichever is larger
SWEEP_FRACTIONS = (-2, -1, 0.0,1, 2)   # angle offsets tried around the prediction (x one step)
SWEEP_VOXEL     = 0.01    # downsample used when scoring candidate guesses
SWEEP_DIST      = 0.02    # correspondence distance used when scoring candidate guesses
MIN_FITNESS     = 0.2    # final fitness below this -> ICP result rejected
MAX_ROT_CORR    = math.radians(25)   # ICP may not move the guess by more than this ...
MAX_TRANS_CORR  = 0.04             # ... or this (measured at the target centroid)
TARGET_WINDOW   = 3       # number of recent aligned frames used as the ICP target
BUILD_MESH      = True   # run Reconstruct_surface() on the merged cloud at the end




def rodrigues(axis, angle):
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


def rotation_about_axis(axis, point, angle):
    """4x4 rotation by `angle` about the line through `point` with direction `axis`."""
    R = rodrigues(axis, angle)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(point) - R @ np.asarray(point)
    return T


def axis_from_transform(T):
    """Screw decomposition of a rigid transform.
    Returns (axis, point_on_axis, angle) with angle in [0, pi], or None if there is no rotation.
    For a turntable the relative step between two frames is a rotation about the turntable axis,
    so this recovers the axis (direction + a point on it) from an alignment result."""
    R, t = T[:3, :3], T[:3, 3]
    angle = math.acos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    if angle < 1e-4:
        return None
    s = math.sin(angle)
    if s > 1e-3:
        axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * s)
    else:                                   # angle ~ pi: axis is the eigenvector with eigenvalue 1
        w, v = np.linalg.eig(R)
        axis = np.real(v[:, np.argmin(np.abs(w - 1))])
    axis = axis / np.linalg.norm(axis)
    t_perp = t - (t @ axis) * axis          # drop any slide along the axis
    point = np.linalg.lstsq(np.eye(3) - R, t_perp, rcond=None)[0]
    point = point - (point @ axis) * axis   # closest point on the axis to the origin
    return axis, point, angle


def flying_pixel_mask(disp):
    """disp: (H, W) torch tensor. False where the local disparity range is large (depth edges)."""
    d = disp[None, None]
    dmax = torch.nn.functional.max_pool2d(d, 3, 1, 1)
    dmin = -torch.nn.functional.max_pool2d(-d, 3, 1, 1)
    thr = torch.clamp(disp * EDGE_DISP_REL, min=EDGE_DISP_PX)
    return (dmax - dmin)[0, 0] <= thr


def roi_mask(points, axis, point, radius, plane=None, height=ROI_HEIGHT, margin=PLANE_MARGIN):
    """points: (N,3) torch tensor. Keeps points inside a cylinder around the turntable axis,
    above the turntable surface. The cylinder maps onto itself under the turntable rotation, so
    the same crop is valid for every frame."""
    a = torch.as_tensor(axis, dtype=points.dtype, device=points.device)
    p0 = torch.as_tensor(point, dtype=points.dtype, device=points.device)
    rel = points - p0
    along = rel @ a
    radial = (rel - along[:, None] * a).norm(dim=1)
    keep = radial < radius
    if plane is not None:
        n = torch.as_tensor(plane[0], dtype=points.dtype, device=points.device)
        q = torch.as_tensor(plane[1], dtype=points.dtype, device=points.device)
        h = (points - q) @ n
        keep &= (h > margin) & (h < height)
    else:
        keep &= along.abs() < height
    return keep



def fit_turntable_plane(points, axis_hint, dist=0.004, max_tilt_deg=25.0):
    """RANSAC the turntable top out of `points` (numpy, already cropped around the table).
    Only accepts a plane whose normal is within max_tilt_deg of axis_hint, so a wall or a flat
    face of the object is not mistaken for the table. Returns (normal, point) or None.
    The normal is oriented towards the side where most of the remaining points are (the object)."""
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.astype(np.float64)))
    pc = pc.voxel_down_sample(0.005)
    allpts = np.asarray(pc.points).copy()
    for _ in range(3):
        if len(pc.points) < 100:
            break
        model, inl = pc.segment_plane(dist, 3, 500)
        n = np.array(model[:3])
        n /= np.linalg.norm(n)
        if abs(n @ axis_hint) > math.cos(math.radians(max_tilt_deg)):
            q = np.asarray(pc.points)[inl].mean(axis=0)
            h = (allpts - q) @ n
            if (h > 0.01).sum() < (h < -0.01).sum():
                n = -n
            return n, q
        pc = pc.select_by_index(inl, invert=True)
    return None


class TurntableTracker:
    """Pose chain + turntable-axis estimate.
    T_prev maps the previous camera frame into the world (= first camera frame).
    Because the turntable steps by the same rotation every shot, the *relative* step
    D = inv(T_{k-1}) @ T_k is (nearly) constant, so the best guess for frame k is T_{k-1} @ D,
    not T_{k-1} (which is what reusing the previous result directly does)."""

    def __init__(self):
        self.T_prev = None
        self.recent = []            # last aligned frames (tensor clouds with normals + colours)
        self.steps = []             # accepted relative steps: (axis, point, signed_angle)
        self.ref_axis = None
        self.plane = None           # (normal, point) turntable surface in camera coords
        self.dtheta = None
        self.displacement = None

    # ---------------- setup -------------------------------------------------------
    def configure(self, dtheta, displacement=None):
        self.dtheta = dtheta
        if displacement is not None:
            self.displacement = displacement

    def prior_axis(self):
        """Axis before any step has been measured: plane normal if known, else camera Y,
        through (0, 0, displacement) as in your commented-out rotation formulas."""
        a = np.array([0.0, 1.0, 0.0]) if self.plane is None else np.asarray(self.plane[0])
        p = np.array([0.0, 0.0, self.displacement if self.displacement is not None else 0.0])
        if self.plane is not None:                      # slide the point onto the table surface
            n, q = self.plane
            p = p - ((p - q) @ n) * n
        return a, p

    def axis_estimate(self):
        """(axis, point, signed step angle) from accepted steps, or None."""
        if not self.steps:
            return None
        ax = np.array([s[0] for s in self.steps])
        pt = np.array([s[1] for s in self.steps])
        an = np.array([s[2] for s in self.steps])
        a = ax.mean(axis=0)
        a /= np.linalg.norm(a)
        p = np.median(pt, axis=0)
        p -= (p @ a) * a
        return a, p, float(np.median(an))

    def roi_axis(self):
        est = self.axis_estimate()
        return (est[0], est[1]) if est is not None else self.prior_axis()

    # ---------------- prediction ----------------------------------------------------
    def predict_candidates(self):
        """Candidate world poses for the next frame (prediction + small angle sweep)."""
        est = self.axis_estimate()
        if est is not None:
            a, p, ang = est
            Ds = [rotation_about_axis(a, p, ang * (1 + f)) for f in SWEEP_FRACTIONS]
        else:                                            # no measured step yet: try both directions
            a, p = self.prior_axis()
            Ds = [rotation_about_axis(a, p, s * self.dtheta * (1 + f))
                  for s in (1, -1) for f in SWEEP_FRACTIONS]
        return [self.T_prev @ D for D in Ds]

    # ---------------- bookkeeping ---------------------------------------------------
    def accept(self, T_new, learn=True):
        """Advance the pose chain. learn=False keeps a predicted pose out of the axis estimate."""
        if learn:
            D = np.linalg.inv(self.T_prev) @ T_new
            sc = axis_from_transform(D)
            if sc is not None:
                a, p, ang = sc
                if self.ref_axis is None:
                    self.ref_axis = a
                if a @ self.ref_axis < 0:
                    a, ang = -a, -ang
                self.steps.append((a, p, ang))
                self.steps = self.steps[-20:]
        self.T_prev = T_new

    def skip(self):
        """Frame unusable (ROI empty): advance the pose by the predicted step so the chain stays in step."""
        est = self.axis_estimate()
        if est is not None and self.T_prev is not None:
            self.T_prev = self.T_prev @ rotation_about_axis(est[0], est[1], est[2])

    def local_target(self):
        tgt = o3d.t.geometry.PointCloud()
        for c in self.recent:
            Set_PCD(tgt, c)
        return tgt


def pose_score(src_ds, tgt_ds, T):
    r = o3d.t.pipelines.registration.evaluate_registration(
        src_ds, tgt_ds, SWEEP_DIST, o3d.core.Tensor(np.asarray(T, dtype=np.float64)))
    return r.fitness - 0.25 * r.inlier_rmse / SWEEP_DIST, r.fitness

def sweep_initial_guess(src, tgt, candidates):
    """Score each candidate pose by geometric overlap and return the best (pose, score, fitness)."""
    src_d = src.voxel_down_sample(SWEEP_VOXEL)
    tgt_d = tgt.voxel_down_sample(SWEEP_VOXEL)
    best = None
    for T in candidates:
        score, fit = pose_score(src_d, tgt_d, T)
        if best is None or score > best[1]:
            best = (T, score, fit)
    return best

def Reconstruct_surface(pcd, voxel=0.002, depth=9, trim_quantile=0.05, cluster_eps=0.01):
    """Merged tensor cloud -> triangle mesh. Drops stray clusters and low-density Poisson skin."""
    pc = pcd.to_legacy().voxel_down_sample(voxel)
    pc, _ = pc.remove_statistical_outlier(20, 2.0)
    labels = np.array(pc.cluster_dbscan(eps=cluster_eps, min_points=30))
    if labels.size and labels.max() >= 0:
        biggest = np.bincount(labels[labels >= 0]).argmax()
        pc = pc.select_by_index(np.where(labels == biggest)[0])
    if not pc.has_normals():
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 5, max_nn=30))
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=depth)
    dens = np.asarray(dens)
    mesh.remove_vertices_by_mask(dens < np.quantile(dens, trim_quantile))
    mesh = mesh.crop(pc.get_axis_aligned_bounding_box())
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


ICP_VOXELS   = [0.1, 0.05, 0.025]     # unchanged from your version; tighten once the ROI crop is in
ICP_MAX_DIST = [0.5, 0.14, 0.07]


def Local_ICP(new_pcd, old_pcd, init_T):
    """Multi-scale colored ICP. init_T: 4x4 numpy source->target guess."""
    voxel_sizes = o3d.utility.DoubleVector(ICP_VOXELS)
    criteria_list = [
        o3d.t.pipelines.registration.ICPConvergenceCriteria(relative_fitness=0.0001,
                                                            relative_rmse=0.0001,
                                                            max_iteration=100),
        o3d.t.pipelines.registration.ICPConvergenceCriteria(0.00001, 0.00001, 15),
        o3d.t.pipelines.registration.ICPConvergenceCriteria(0.000001, 0.000001, 10)
    ]
    max_correspondence_distances = o3d.utility.DoubleVector(ICP_MAX_DIST)
    init_source_to_target = o3d.core.Tensor(np.asarray(init_T, dtype=np.float64))

    sigma = 0.1
    Robust_kenrel = o3d.t.pipelines.registration.robust_kernel.RobustKernel(
        o3d.t.pipelines.registration.robust_kernel.RobustKernelMethod.TukeyLoss, sigma)
    estimation = o3d.t.pipelines.registration.TransformationEstimationForColoredICP(Robust_kenrel)

    return o3d.t.pipelines.registration.multi_scale_icp(
        new_pcd, old_pcd, voxel_sizes, criteria_list,
        max_correspondence_distances, init_source_to_target, estimation)

def Sort_PCD(pcd, pcd_1, clean_pcd, tracker):
    """Align clean_pcd (camera frame) into the world frame and merge it into pcd."""
    if tracker.T_prev is None:                         # first frame defines the world frame
        Set_PCD(pcd, clean_pcd)
        tracker.recent = [clean_pcd]
        tracker.T_prev = np.eye(4)
        return tracker

    target = tracker.local_target()

    # 1. predicted pose (+ angle sweep about the estimated axis), pick the best overlap
    T0, score0, fit0 = sweep_initial_guess(clean_pcd, target, tracker.predict_candidates())

    # 2. refine with colored ICP from that start
    result = Local_ICP(clean_pcd, target, T0)
    T_icp = result.transformation.numpy().astype(np.float64)

    # 3. sanity gate: a bad ICP result must not become the seed for every later frame
    c = target.point.positions.numpy().mean(axis=0)
    delta = np.linalg.inv(T0) @ T_icp
    rot_corr = math.acos(np.clip((np.trace(delta[:3, :3]) - 1) / 2, -1, 1))
    trans_corr = np.linalg.norm((delta @ np.append(c, 1.0))[:3] - c)
    src_d, tgt_d = clean_pcd.voxel_down_sample(SWEEP_VOXEL), target.voxel_down_sample(SWEEP_VOXEL)
    score_icp, fit_icp = pose_score(src_d, tgt_d, T_icp)

    reasons = []
    if fit_icp < MIN_FITNESS:                 reasons.append(f"fitness {fit_icp:.2f}")
    if score_icp < score0 - 0.05:             reasons.append("worse than the guess")
    if rot_corr > MAX_ROT_CORR:               reasons.append(f"rot corr {math.degrees(rot_corr):.1f} deg")
    if trans_corr > MAX_TRANS_CORR:           reasons.append(f"trans corr {trans_corr:.3f}")

    if reasons:
        print("ICP rejected (" + ", ".join(reasons) + ") -> keeping predicted pose, frame not merged")
        tracker.accept(T0, learn=False)
        return tracker

    clean_pcd.transform(o3d.core.Tensor(T_icp))
    non_overlap =filter(pcd,clean_pcd,0.005) 
   
    Set_PCD(pcd, non_overlap)
    tracker.recent = (tracker.recent + [clean_pcd])[-TARGET_WINDOW:]
    tracker.accept(T_icp, learn=True)

    est = tracker.axis_estimate()
    if est is not None and tracker.plane is not None:
        tilt = math.degrees(math.acos(min(1.0, abs(est[0] @ tracker.plane[0]))))
        print(f"step {math.degrees(est[2]):.2f} deg, axis vs table normal {tilt:.1f} deg, fitness {fit_icp:.2f}")
    return tracker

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

def filter(old_pcd,new_pcd,threshold):


 position_pcd =old_pcd.point.positions
 position_pcd_1 =new_pcd.point.positions

 nns = o3d.core.nns.NearestNeighborSearch(position_pcd)
 nns.knn_index()
 _,distances = nns.knn_search(position_pcd_1,knn=1)

 mask_filter =distances[:,0]>threshold 

 pcd_output = new_pcd.select_by_mask(mask_filter)

 return pcd_output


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
  pcd = o3d.t.geometry.PointCloud()
  pcd_holding_1 = o3d.t.geometry.PointCloud()
  Transformation = TurntableTracker()
  app.add_window(vis)
  Normals = o3d.t.geometry.LineSet()
else:  
  vis = o3d.visualization.Visualizer()
  pcd = o3d.geometry.PointCloud()


Mode(args.mode,vis,pcd)
Three_D_scanner(args, vis, pcd ,Transformation)
#demo(args,vis)
#Video(args,vis)
# Keeps the image open for longer 


if args.mode == "tensor" :
 app.run()
else:
 vis.run()
   
   


