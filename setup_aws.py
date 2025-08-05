import boto3
import os
import cv2
import numpy as np
from config.settings import AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION

def create_collection():
    """Create the Rekognition collection"""
    client = boto3.client(
        'rekognition',
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        region_name=AWS_REGION
    )
    
    try:
        response = client.create_collection(CollectionId='staff_vip_collection')
        print(f"✅ Collection created: {response['CollectionArn']}")
        return True
    except client.exceptions.ResourceAlreadyExistsException:
        print("ℹ️ Collection already exists")
        return True
    except Exception as e:
        print(f"❌ Error creating collection: {e}")
        return False

def create_sample_images():
    """Create sample images for testing"""
    # Create directories
    os.makedirs('data/staff', exist_ok=True)
    os.makedirs('data/vip', exist_ok=True)
    
    # Create sample staff images
    staff_names = ['john_smith', 'jane_doe', 'mike_wilson']
    for name in staff_names:
        # Create a simple image with text
        img = np.zeros((300, 300, 3), dtype=np.uint8)
        cv2.putText(img, f"Staff: {name.replace('_', ' ').title()}", (30, 150), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imwrite(f"data/staff/{name}.jpg", img)
        print(f"📸 Created staff image: {name}.jpg")
    
    # Create sample VIP images
    vip_names = ['alex_taylor', 'sarah_johnson', 'david_brown']
    for name in vip_names:
        # Create a simple image with text
        img = np.zeros((300, 300, 3), dtype=np.uint8)
        cv2.putText(img, f"VIP: {name.replace('_', ' ').title()}", (30, 150), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imwrite(f"data/vip/{name}.jpg", img)
        print(f"📸 Created VIP image: {name}.jpg")

def index_faces():
    """Index faces in the collection"""
    client = boto3.client(
        'rekognition',
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        region_name=AWS_REGION
    )
    
    # Index staff faces
    print("\n🔍 Indexing staff faces...")
    staff_images = [f for f in os.listdir('data/staff') if f.endswith('.jpg')]
    for image_name in staff_images:
        person_id = os.path.splitext(image_name)[0]
        try:
            with open(f"data/staff/{image_name}", 'rb') as image_file:
                response = client.index_faces(
                    CollectionId='staff_vip_collection',
                    Image={'Bytes': image_file.read()},
                    ExternalImageId=f"STAFF_{person_id}",
                    DetectionAttributes=['ALL']
                )
                print(f"✅ Indexed staff: {person_id}")
        except Exception as e:
            print(f"❌ Error indexing {image_name}: {e}")
    
    # Index VIP faces
    print("\n🔍 Indexing VIP faces...")
    vip_images = [f for f in os.listdir('data/vip') if f.endswith('.jpg')]
    for image_name in vip_images:
        person_id = os.path.splitext(image_name)[0]
        try:
            with open(f"data/vip/{image_name}", 'rb') as image_file:
                response = client.index_faces(
                    CollectionId='staff_vip_collection',
                    Image={'Bytes': image_file.read()},
                    ExternalImageId=f"VIP_{person_id}",
                    DetectionAttributes=['ALL']
                )
                print(f"✅ Indexed VIP: {person_id}")
        except Exception as e:
            print(f"❌ Error indexing {image_name}: {e}")

def verify_setup():
    """Verify the setup was successful"""
    client = boto3.client(
        'rekognition',
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        region_name=AWS_REGION
    )
    
    try:
        # List collections
        response = client.list_collections()
        if 'staff_vip_collection' in response['CollectionIds']:
            print("\n✅ Collection 'staff_vip_collection' exists")
        else:
            print("\n❌ Collection 'staff_vip_collection' not found")
            return False
        
        # List faces in collection
        response = client.list_faces(CollectionId='staff_vip_collection')
        face_count = len(response['Faces'])
        print(f"✅ Found {face_count} faces in collection")
        
        if face_count > 0:
            print("\n📋 Sample faces in collection:")
            for face in response['Faces'][:3]:  # Show first 3
                print(f"   - {face['ExternalImageId']} (Face ID: {face['FaceId']})")
        
        return True
    except Exception as e:
        print(f"❌ Verification failed: {e}")
        return False

if __name__ == "__main__":
    print("🚀 Setting up AWS Rekognition for Facial Recognition...")
    
    # Create sample images
    create_sample_images()
    
    # Create collection
    if create_collection():
        # Index faces
        index_faces()
        
        # Verify setup
        if verify_setup():
            print("\n🎉 AWS Rekognition setup completed successfully!")
        else:
            print("\n⚠️ Setup verification failed. Please check your configuration.")
    else:
        print("\n❌ Failed to create collection. Please check your AWS credentials and permissions.")