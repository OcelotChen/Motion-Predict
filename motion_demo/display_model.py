"""Detailed mannequin meshes and simplified rig over the original MyoSim model.

Display geoms have zero mass and no collision masks. The biological model stays
intact. Compile-time and dynamic checks reject accidental changes to physics.
"""
import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator


def draw_axes(scene,model,data):
    for i in range(model.njnt):
        name=model.joint(i).name
        if not any(name.startswith(p) for p in ['shoulder_elv_','elbow_flexion_','hip_flexion_','knee_angle_r','knee_angle_l','ankle_angle_','flexion_']):continue
        g=scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_ARROW,np.array([.004,0,0]),data.xanchor[i],np.eye(3).ravel(),np.array([.1,.65,.85,1.],dtype=np.float32))
        mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_ARROW,.004,data.xanchor[i]-data.xaxis[i]*.07,data.xanchor[i]+data.xaxis[i]*.10)
        scene.ngeom+=1


def frame(a,b):
    z=np.asarray(b)-a; length=np.linalg.norm(z); z=z/length
    x=np.cross([0,1,0],z)
    if np.linalg.norm(x)<1e-6:x=np.cross([1,0,0],z)
    x/=np.linalg.norm(x)
    return np.column_stack([x,np.cross(z,x),z]),length


def surface(profile, detail=None):
    """Closed cross-section loft. Profile rows: z, half-width, half-depth."""
    p=np.asarray(profile); n=64; rings=48
    zs=np.linspace(p[0,0],p[-1,0],rings)
    width=PchipInterpolator(p[:,0],p[:,1]); depth=PchipInterpolator(p[:,0],p[:,2])
    vertices=[]
    for z in zs:
        rx=float(width(z)); ry=float(depth(z))
        for a in np.linspace(0,2*np.pi,n,endpoint=False):
            x,y=rx*np.cos(a),ry*np.sin(a)
            if detail is not None:x,y=detail(x,y,z,rx,ry)
            vertices.append([x,y,z])
    vertices += [[0,0,zs[0]],[0,0,zs[-1]]]
    faces=[]
    for r in range(rings-1):
        for j in range(n):
            a=r*n+j;b=r*n+(j+1)%n;c=b+n;d=a+n
            faces.extend([[a,b,c],[a,c,d]])
    for j in range(n):
        faces.extend([[rings*n,(j+1)%n,j],[rings*n+1,(rings-1)*n+j,(rings-1)*n+(j+1)%n]])
    return np.array(vertices),np.array(faces)


def build(myo_sim, *, return_spec=False):
    spec=myo_sim.load_spec('myofullbody')
    original=spec.compile(); ref=mujoco.MjData(original);mujoco.mj_forward(original,ref)
    for g in spec.geoms:
        if g.parent.name!='world':g.group=5
    mapping=[]
    def mesh(body,name,vertices,faces,group=3,colour=(.44,.47,.51,1)):
        bid=original.body(body).id
        rotation=ref.xmat[bid].reshape(3,3)
        local=(np.asarray(vertices)-ref.xpos[bid])@rotation
        spec.add_mesh(name=name,uservert=local.ravel().tolist(),userface=np.asarray(faces).ravel().tolist(),smoothnormal=True)
        spec.body(body).add_geom(name=name,type=mujoco.mjtGeom.mjGEOM_MESH,meshname=name,
            mass=0,density=0,contype=0,conaffinity=0,group=group,rgba=colour)
        mapping.append(dict(display=name,source_body=body,group=group))
    def loft(body,name,profile,center,rotation=np.eye(3),detail=None):
        v,f=surface(profile,detail);mesh(body,name,v@rotation.T+center,f)
    def ellipsoid(body,name,center,size,colour=(.44,.47,.51,1),group=3):
        profile=[[z*size[2],max(.001,np.sqrt(max(0,1-z*z)))*size[0],max(.001,np.sqrt(max(0,1-z*z)))*size[1]] for z in np.linspace(-1,1,30)]
        v,f=surface(profile);mesh(body,name,v+center,f,group,colour)
    def pos(body):return ref.xpos[original.body(body).id].copy()
    def bone(body,name,a,b,width=.025):
        rotation,length=frame(a,b)
        v=np.array([[0,0,0],[-width,0,length*.24],[0,-width,length*.24],[width,0,length*.24],[0,width,length*.24],[0,0,length]])
        f=[[0,2,1],[0,3,2],[0,4,3],[0,1,4],[5,1,2],[5,2,3],[5,3,4],[5,4,1]]
        mesh(body,'rig_'+name,v@rotation.T+a,f,4,(.72,.76,.65,1))
        ellipsoid(body,'rig_joint_'+name,a,[min(width*.4,.011)]*3,(.27,.32,.34,1),4)
    cx=pos('pelvis')[0]
    def chest_detail(x,y,z,rx,ry):
        if y<0:
            pec=.019*np.exp(-((abs(x)-.082)/.065)**2-((z-.20)/.072)**2)
            y-=pec*(-y/ry)**2
        return x,y
    loft('torso','shell_chest',[[0,.105,.07],[.035,.122,.083],[.10,.151,.098],[.18,.171,.10],[.25,.162,.089],[.29,.119,.065],[.32,.046,.04]],
         np.array([cx,.15,1.225]),detail=chest_detail)
    loft('Abdomen','shell_abdomen',[[0,.092,.065],[.025,.108,.076],[.07,.105,.077],[.11,.113,.079],[.145,.112,.073]],np.array([cx,.145,1.065]))
    loft('pelvis','shell_pelvis',[[0,.055,.05],[.025,.105,.078],[.07,.135,.09],[.11,.136,.086],[.155,.098,.066]],np.array([cx,.15,.90]))
    loft('head','shell_head',[[-.10,.035,.041],[-.077,.061,.062],[-.02,.074,.084],[.055,.076,.079],[.10,.051,.055],[.125,.004,.004]],np.array([cx,.166,1.66]))
    ellipsoid('head','joint_neck',np.array([cx,.185,1.54]),[.039,.04,.042],(.18,.21,.25,1))
    ellipsoid('Abdomen','joint_waist',np.array([cx,.15,1.06]),[.095,.068,.025],(.18,.21,.25,1))
    bone('pelvis','pelvis',np.array([cx,.15,.93]),np.array([cx,.15,1.06]),.06)
    bone('lumbar5','spine',pos('lumbar5'),pos('cervical_spine'),.05)
    bone('head','neck_head',np.array([cx,.185,1.51]),np.array([cx,.185,1.77]),.035)
    for side in ['r','l']:
        bone('clavicle_'+side,'clavicle_'+side,pos('cervical_spine'),pos('humerus_'+side),.014)
        bone('pelvis','hip_link_'+side,np.array([cx,.15,1.0]),pos('femur_'+side),.016)
        bone('lunate_'+side,'palm_'+side,pos('lunate_'+side),pos('3proxph_'+side),.013)
        for start,end,rx,ry,desc in [('humerus_','ulna_',.052,.059,'upper_arm'),('ulna_','lunate_',.037,.047,'forearm'),('femur_','tibia_',.073,.083,'thigh'),('tibia_','talus_',.051,.066,'calf')]:
            a,b=pos(start+side),pos(end+side);rotation,length=frame(a,b)
            profile=[[t*length,rx*rw,ry*rd] for t,rw,rd in [(.08,.58,.58),(.13,.87,.85),(.28,1,1),(.48,.95,.93),(.70,.74,.77),(.85,.57,.59),(.92,.53,.53)]]
            loft(start+side,'shell_'+desc+'_'+side,profile,a,rotation)
            bone(start+side,desc+'_'+side,a,b)
        ellipsoid('humerus_'+side,'shell_deltoid_'+side,pos('humerus_'+side)+[0,0,-.013],[.063,.069,.061])
        for body,radius in [('femur_',.042),('tibia_',.036),('talus_',.028),('ulna_',.028),('lunate_',.021)]:
            ellipsoid(body+side,'joint_'+body+side,pos(body+side),[radius]*3,(.18,.21,.25,1))
        ellipsoid('lunate_'+side,'shell_palm_'+side,pos('lunate_'+side)+[0,0,-.042],[.022,.039,.045])
        foot=pos('calcn_'+side)+[0,-.08,-.005]
        ellipsoid('calcn_'+side,'shell_foot_'+side,foot,[.047,.12,.04])
        bone('calcn_'+side,'foot_'+side,pos('talus_'+side),pos('toes_'+side),.02)
        for stem in ['proximal_thumb_','distal_thumb_','2proxph_','midph2_','distph2_','3proxph_','midph3_','distph3_','4proxph_','midph4_','distph4_','5proxph_','midph5_','distph5_']:
            bid=original.body(stem+side).id;a=ref.xpos[bid]
            children=np.flatnonzero(original.body_parentid==bid)
            b=ref.xpos[children[0]] if len(children) else a+[0,0,-.02]
            rot,length=frame(a,b)
            loft(stem+side,'shell_'+stem+side,[[0,.006,.006],[.004,.009,.009],[length*.7,.008,.008],[length*.94,.004,.005]],a,rot)
            bone(stem+side,stem+side,a,b,.005)
            ellipsoid(stem+side,'joint_'+stem+side,a,[.0065]*3,(.18,.21,.25,1))
    model=spec.compile();data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    # Added display geoms may renumber geoms, so check original collision records by name/id mapping.
    fields=['body_parentid','body_mass','body_inertia','body_pos','body_quat','jnt_type','jnt_bodyid','jnt_axis','jnt_pos','jnt_range','jnt_limited','qpos0','dof_damping','dof_armature','actuator_trnid','actuator_gainprm','actuator_biasprm','actuator_dynprm','actuator_ctrlrange','tendon_range','tendon_stiffness','tendon_damping']
    checks={name:bool(np.array_equal(getattr(original,name),getattr(model,name))) for name in fields}
    checks['counts']=all(getattr(original,n)==getattr(model,n) for n in ['nbody','njnt','nq','nv','nu','ntendon','neq'])
    display_names={p['display'] for p in mapping}
    original_indices=[i for i in range(model.ngeom) if model.geom(i).name not in display_names]
    assert len(original_indices)==original.ngeom
    for name in ['geom_bodyid','geom_type','geom_size','geom_pos','geom_quat','geom_contype','geom_conaffinity','geom_friction','geom_solref','geom_solimp']:
        checks[name]=bool(np.array_equal(getattr(original,name),getattr(model,name)[original_indices]))
    assert all(checks.values()),checks
    # Dynamics at default and perturbed poses must match despite extra display meshes.
    differences=[]
    for seed in [0,1,2]:
        rng=np.random.default_rng(seed);velocity=rng.normal(0,.02,model.nv)
        for m,d in [(original,ref),(model,data)]:
            d.qpos[:]=m.qpos0;mujoco.mj_integratePos(m,d.qpos,velocity,.1)
            d.qvel[:]=velocity;d.ctrl[:]=.05;mujoco.mj_forward(m,d)
        differences.append(float(np.max(np.abs(ref.qacc-data.qacc))))
    assert max(differences)<1e-9,differences
    mujoco.mj_resetData(model,data);mujoco.mj_forward(model,data)
    result = (model,data,dict(checks=checks,max_acceleration_difference=max(differences),display_mapping=mapping,
        joints=model.njnt,velocity_dofs=model.nv,actuators=model.nu,tendons=model.ntendon))
    return (*result, spec) if return_spec else result
