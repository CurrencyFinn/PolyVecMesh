from xml.etree import ElementTree as ET
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import math
from numba import jit
import os
from collections import deque
 

### TODO
### Functionality
# Multiregion + VTK coloring
# Smarter selection of cells that are outside the plane when using implicit clip, \
#       e.g. before making cells selecting points that have issues to filter off, \
#       perhaps create a distance inveral for maxDistanceOffSlice or as a coordinate
# Auto select maxDistanceOffSlice -> Own slicing tool pretty much
### Bug
# Debug plot coloring not correct as removal of some of the faces, arrays are inconisistent

class PolyVecMesh:
    """
    Load a VTU mesh file and extract 2D slices for visualization in matplotlib.

    Parameters
    ----------
    fileName : str
        Path to the VTU file.
    sliceOrigin : tuple or None, default=None
        Origin of the slicing plane (x, y, z). Only the component along
        `normalPlaneDirection` is used. If None, computed from mesh midpoint.
    debug : int, default=0
        Enable debug mode for coloring and labeling of cells.
    normalPlaneDirection : int or None, default=None
        Axis normal to the slicing plane: 0=x, 1=y, 2=z. Auto-selected if None.
    tol : float, default=1e-3
        Tolerance for filtering hexahedral edges along the normal direction.
    planeSide : int, default=1
        Side of the plane to include: 1 = along normal, -1 = opposite.

    Attributes
    ----------
    region : dict
        Dict from all mesh names including all reference data, such as points etc.
    colors : list
        List of colors corresponding to `polygons` segments.
    basedir : string
        Relative directory from vtm filename.
    names : list
        List of all sub mesh names, if only one region then named `internalMesh`.
    facesHexaHedral : np.ndarray (6,4)
        Array of hexahedral faces. Each row corresponds to a face of the hexahedron, 
        and contains the indices of the four vertices that form that face.
    """
    def __init__(
            self, fileName, sliceOrigin=None, 
            debug=0, normalPlaneDirection=None, tol=1e-3, planeSide=1):
        
        self.fileName = fileName
        self.tol = tol
        self.epsilon = 0.1
        self.debug = debug
        self.planeSide= planeSide

        self.names = []
        self.regions = {}

        self.basedir = os.path.dirname(self.fileName)

        self.facesHexaHedral = np.array(
            ((0,1,2,3),   # Face 0  bottom
            (4,5,6,7),    # Face 1  top
            (0,4,5,1),    # Face 2  side
            (1,5,6,2),    # Face 3  side
            (2,6,7,3),    # Face 4  side
            (3,7,4,0)),   # Face 5  side
            dtype=np.int8
        )

        self.readMultiRegion()

        for region in self.regions:
            self.sliceOrigin = sliceOrigin
            self.normalPlaneDirection = normalPlaneDirection
            self.colors = None

            self.loadVTU(region)

    def readMultiRegion(self):
        tree = ET.parse(self.fileName)
        root = tree.getroot()
        allBlocks = root.find("vtkMultiBlockDataSet")
        if len(allBlocks) == 1: # No multiregion then use the data array immediately
            meshInfo = allBlocks[0]
            meshName = meshInfo.attrib["name"]
            meshRelativeLocation = meshInfo.attrib["file"]
            self.regions[meshName] = {
                "file": os.path.join(self.basedir, meshRelativeLocation)
            }
            self.names.append(meshName)
        else:
            for block in allBlocks:
                meshName = block.attrib["name"]
                meshInfo = block.find("DataSet")
                meshRelativeLocation = meshInfo.attrib["file"]
                self.regions[meshName] = {
                "file": os.path.join(self.basedir, meshRelativeLocation)
                }
                self.names.append(meshName)

    def loadVTU(self, regionName):   
        """
        Load VTU file and parse points, connectivity, offsets, cell types, faces, and face offsets from XML format.
        
        Attributes
        ----------
         nCells : int
            Number of cells in the mesh.
        points : ndarray
            Array of mesh points (coordinates).
        connectivity : ndarray
            Cell connectivity array (point indices per cell).
        offsets : ndarray
            Offsets into the connectivity array per cell.
        cellTypes : ndarray
            Array of VTK cell types.
        sliceCoordinate : float
            Coordinate along `normalPlaneDirection` defining the slicing plane.
        faces : ndarray
            Array of face definitions for polyhedral cells.
        faceOffsets : ndarray
            Offsets into the `faces` array per cell.

        """
        # Load VTU XML
        regionFile = self.regions[regionName]["file"]
        tree = ET.parse(regionFile)
        root = tree.getroot()
        meshData = root[0].find("Piece")

        nCells = int(meshData.attrib['NumberOfCells'])

        # Read points
        pointDataXML = meshData.find(".//DataArray[@Name='Points']")
        nComponents = int(pointDataXML.attrib["NumberOfComponents"])
        pointTypeStr = pointDataXML.attrib["type"]

        pointTyping = np.float32 if pointTypeStr == "Float32" else np.float64
        txt = pointDataXML.text.strip().split() 
        pointData = np.array(txt, dtype=pointTyping)   
        points = pointData.reshape(-1, nComponents)

        # Auto compute the normal direction of plane taken and origin
        if self.normalPlaneDirection == None:
            ranges = points.max(axis=0) - points.min(axis=0)
            normalPlaneDirection = np.argmin(ranges)
        if self.sliceOrigin == None:
            mins = points.min(axis=0)
            maxs = points.max(axis=0)
            midpoint = 0.5 * (mins + maxs)
            sliceOrigin = midpoint

        # Read connectivity
        connectivityDataXML = meshData.find(".//DataArray[@Name='connectivity']")
        connecitivityTyping = np.int64 if connectivityDataXML.attrib["type"] == "Int64" else np.int32
        connectivity = np.fromstring(connectivityDataXML.text, sep=' ', dtype=connecitivityTyping)

        # Read offsets
        offsetsDataXML = meshData.find(".//DataArray[@Name='offsets']")
        offsetsTyping = np.int64 if offsetsDataXML.attrib["type"] == "Int64" else np.int32
        offsets = np.fromstring(offsetsDataXML.text, sep=' ', dtype=offsetsTyping)
        if offsets.size == 0 or offsets[0] != 0: # Safe indexing 
            offsets = np.insert(offsets, 0, 0)

        # Read cell types
        cellTypesXML = meshData.find(".//DataArray[@Name='types']")
        cellTypes = np.fromstring(cellTypesXML.text, sep=' ', dtype=np.uint8)

        # Read faces
        facesDataXML = meshData.find(".//DataArray[@Name='faces']")
        facesType = np.int64 if facesDataXML.attrib["type"] == "Int64" else np.int32
        faces = np.fromstring(facesDataXML.text, sep=' ', dtype=facesType)

        # Read face offsets
        faceOffsetsXML = meshData.find(".//DataArray[@Name='faceoffsets']")
        offsetsType = np.int64 if faceOffsetsXML.attrib["type"] == "Int64" else np.int32
        faceOffsets = np.fromstring(faceOffsetsXML.text, sep=' ', dtype=offsetsType)


        self.regions[regionName] = {
                "nCells": nCells,
                "points": points,
                "connectivity": connectivity,
                "offsets": offsets,
                "cellTypes": cellTypes,
                "faces": faces,
                "faceOffsets": faceOffsets,
                "sliceOrigin":sliceOrigin,
                "normalPlaneDirection":normalPlaneDirection,
            }
        
    def generate_cell_lines(self, cellPoints, cellIndex):
        """Extracts and projects the 3D points of a given cell (polyhedron or hexahedron) onto 2D, generating line segments for visualization and optionally assigning debug colors"""
        # VTK_POLYHEDRON (42) ### Do not use cellPoints but create all faces
        allPts3D = []
        if self.cellTypes[cellIndex] == 42:
            faceOffsetValue = self.faceOffsets[cellIndex]
            if faceOffsetValue >= len(self.faces):
                return []
            nFaces = self.faces[faceOffsetValue]
            idx = faceOffsetValue + 1   # first face starts after nFaces

            for _ in range(nFaces): # Go through each face closing
                nVerts = self.faces[idx]
                verts = self.faces[idx+1:idx+1+nVerts]
                pts3D = self.points[verts]
                normal = self.plane_normal(pts3D)  
                if self.is_axis_aligned(
                    normal[self.normalPlaneDirection],
                    tol=self.tol,
                    strict=True,
                    planeSide=self.planeSide
                ): # TODO leaves unwanted slivers motorBike case
                    pts3D = np.vstack([pts3D, pts3D[0]])  # close this face polygon
                    allPts3D.append(pts3D)
                    if self.debug:
                        self.colors.append('red')
                idx += 1 + nVerts

            '''
            # The normal is always correctly computed so no need to adjust this in polyhedron

            allFaceValues = np.concatenate(allPts3D).reshape(-1, 3)
            cell_center = allFaceValues.mean(axis=0)
            for pts3D in allPts3D:
                normal = self.plane_normal(pts3D)
                face_center = pts3D.mean(axis=0)
                if np.dot(normal, face_center - cell_center) < 0:
                    pts3D = pts3D[::-1]  # flip winding
                    normal = -normal   
                    # print("wrong normal")
            '''

        # VTK_HEXAHEDRON (12)
        elif self.cellTypes[cellIndex] == 12 and len(cellPoints) == 8:
            cell_center = cellPoints.mean(axis=0)
            for face in self.facesHexaHedral: # Go through each face closing
                pts3D = cellPoints[face]
                normal = self.plane_normal(pts3D)
                face_center = pts3D.mean(axis=0)
                if np.dot(normal, face_center - cell_center) < 0:
                    pts3D = pts3D[::-1]  # flip winding
                    normal = -normal   
                    #print("wrong normal")

                if self.is_axis_aligned(
                    normal[self.normalPlaneDirection],
                    tol=self.tol,
                    strict=True,
                    planeSide=self.planeSide
                ):
                    pts3D = np.vstack([pts3D, pts3D[0]])  # close the hexahedral
                    allPts3D.append(pts3D)
                    if self.debug:
                        self.colors.append('black')
        else:
            Warning("Unsupported VTK type skipping")
        
        return allPts3D

    @staticmethod
    def unique_ragged(list_):
        """
        Helper function to find unique arrays in a list without sorting. 
        Keeps first occurence deletes duplicates after first occurence.

        Parameters
        ----------
        list_ : list of numpy.ndarray
            List of arrays (possibly ragged) to filter for uniqueness.

        Returns
        -------
        unique_list : list of numpy.ndarray
            List containing only unique arrays from the input list, preserving order.
        """
        seen = set()
        unique_list = []
        for arr in list_:
            h = hash(arr.tobytes())
            if h not in seen:
                seen.add(h)
                unique_list.append(arr)
        return unique_list
    
    @staticmethod
    @jit(nopython=True) 
    def plane_normal(facePoints, method="Newell"):
        """
        Compute a normal for a polygon/hexahedral robustly.

        Parameters
        ----------
        facePoints : numpy.ndarray (N,3) of 3D coordinates
            Array of 3D points on given face.
        method : string
            Type of plane normal calculation. default=Newell

        Returns
        -------
        normal : numpy.ndarray (3)
            Normal unit vector, or [0,0,0] if all points are collinear.
        """

        nPoints = facePoints.shape[0]
        normal = np.zeros(3, dtype=np.float32)

        
        if method == "Newell": 
        # https://www.realtimerendering.com/resources/GraphicsGems/gemsiii/newell.c 
            for i in range(nPoints):
                u = facePoints[i]
                v = facePoints[(i+1) % nPoints]

                normal[0] += (u[1] - v[1]) * (u[2] + v[2])
                normal[1] += (u[2] - v[2]) * (u[0] + v[0])
                normal[2] += (u[0] - v[0]) * (u[1] + v[1])
            
            norm = math.sqrt(normal[0]*normal[0] + normal[1]*normal[1] + normal[2]*normal[2])
            
            if norm > 1e-12: 
                inv = 1.0 / norm
                normal[:] = normal * inv
                return normal

        else:
        # Can lead to floating point isses resulting false negatives in colinearity on boundary layers
            for i in range(nPoints - 2):
                A = facePoints[i]
                B = facePoints[i + 1]
                C = facePoints[i + 2]

                v1 = B - A
                v2 = C - A

                # cross product
                nx = v1[1]*v2[2] - v1[2]*v2[1]
                ny = v1[2]*v2[0] - v1[0]*v2[2]
                nz = v1[0]*v2[1] - v1[1]*v2[0]

                norm = math.sqrt(nx*nx + ny*ny + nz*nz)

                if norm > 1e-12: 
                    inv = 1.0 / norm
                    normal[:] = [nx*inv, ny*inv, nz*inv]
                    return normal
            
        print("Warning: zero normal face detected")
        # all triples were degenerate        
        return normal

    @staticmethod
    @jit(nopython=True)
    def is_axis_aligned(normalComponent, tol=0.25, strict=False, planeSide=0.0):
        """
        Check if a component of a normal vector is aligned with an axis.

        Parameters
        ----------
        normalComponent : float
            The component of the normal vector along a chosen coordinate axis.
        tol : float, default=0.25
            Tolerance for alignment
        strict : bool, optional, default=False
            If True, checks alignment relative to `planeSide`.  
            If False, checks if the face lies on the plane along the axis 
            irrespective of the normal's direction (front or back).  
        planeSide : float, optional, default=0.0
            Reference value for strict alignment, can be -1 or 1. Only used if `strict=True`.

        Returns
        -------
        aligned : bool
            True if the normal component is considered aligned with the axis 
            within the specified tolerance, False otherwise.
        """

        if strict:
            return abs(normalComponent - planeSide) <= tol
        else:
            return abs(normalComponent - 1.0) <= tol or abs(normalComponent + 1.0) <= tol


    def get_cell_faces(self, cell_index):
        """Return the faces of a cell as lists of global VTK point IDs."""

        cell_type = self.cellTypes[cell_index]

        if cell_type == 12:  # VTK_HEXAHEDRON
            start = self.offsets[cell_index]
            end = self.offsets[cell_index + 1]
            point_ids = self.connectivity[start:end]

            if len(point_ids) != 8:
                return []

            return [
                point_ids[face].tolist()
                for face in self.facesHexaHedral
            ]

        elif cell_type == 42:  # VTK_POLYHEDRON
            end = int(self.faceOffsets[cell_index])

            if end < 0 or end > len(self.faces):
                return []

            # VTK faceoffsets are cumulative end offsets.
            # Find the previous valid end offset.
            start = 0
            for i in range(cell_index - 1, -1, -1):
                if self.faceOffsets[i] >= 0:
                    start = self.faceOffsets[i]
                    break

            face_data = self.faces[start:end]

            if len(face_data) == 0:
                return []

            faces = []
            idx = 1
            n_faces = face_data[0]

            for _ in range(n_faces):
                n_vertices = face_data[idx]
                face_ids = face_data[idx + 1:idx + 1 + n_vertices]

                if len(face_ids) != n_vertices:
                    return []

                faces.append(face_ids.tolist())
                idx += n_vertices + 1

            return faces

        return []

    
    def get_parallel_faces(self, cell_index, normal_tol=1e-3):
        """Return all faces parallel to the slicing plane."""

        faces = self.get_cell_faces(cell_index)
        axis = self.normalPlaneDirection

        parallel_faces = []

        for face_ids in faces:

            pts = self.points[face_ids]

            if len(pts) < 3:
                continue

            normal = self.plane_normal(pts)

            if abs(abs(normal[axis]) - 1.0) <= normal_tol:

                parallel_faces.append({
                    "ids": face_ids,
                    "coordinate": np.mean(pts[:, axis])
                })

        return parallel_faces


    @staticmethod
    def get_face_edges(face_ids):
        """Return undirected edges using global point IDs."""

        edges = set()

        n = len(face_ids)

        for i in range(n):
            a = int(face_ids[i])
            b = int(face_ids[(i + 1) % n])

            edges.add(tuple(sorted((a, b))))

        return edges


    def grow_from_seeds(self, regionName, seed_points,
                    normal_tol=1e-3,
                    max_transition_distance=np.inf):
        """
        Grow connected face regions from multiple seed points.

        All seeds share the same visited-face sets, preventing the
        same connected region from being extracted more than once.

        Returns
        -------
        polygons : list
        """

        # Load region.
        if regionName not in self.regions:
            raise ValueError(
                f"Unknown region '{regionName}', available region names: {self.names}"
            )

        region = self.regions[regionName]

        self.nCells = region["nCells"]
        self.points = region["points"]
        self.connectivity = region["connectivity"]
        self.offsets = region["offsets"]
        self.cellTypes = region["cellTypes"]
        self.faces = region["faces"]
        self.faceOffsets = region["faceOffsets"]
        self.sliceOrigin = region["sliceOrigin"]
        self.normalPlaneDirection = region["normalPlaneDirection"]

        axis = self.normalPlaneDirection
        self.sliceCoordinate = self.sliceOrigin[axis]

        # Find cells incident to each mesh point.
        point_to_cells = {}

        for cell_index in range(self.nCells):

            start = self.offsets[cell_index]
            end = self.offsets[cell_index + 1]

            for point_id in self.connectivity[start:end]:
                point_to_cells.setdefault(int(point_id), []).append(cell_index)

        # Extract candidate faces and build edge connectivity once.
        cell_faces = {}
        edge_to_faces = {}

        for cell_index in range(self.nCells):

            faces = self.get_parallel_faces(
                cell_index,
                normal_tol=normal_tol
            )

            if not faces:
                continue

            cell_faces[cell_index] = faces

            for face_index, face in enumerate(faces):

                face_key = (cell_index, face_index)

                for edge in self.get_face_edges(face["ids"]):
                    edge_to_faces.setdefault(edge, []).append(face_key)

        # Shared between all seed points.
        visited_faces = set()
        visited_face_keys = set()
        
        # Convert the faces of this region into 2D polygons.
        polygons = []

        # Process each seed.
        for seed_point in seed_points:

            seed_point = np.asarray(seed_point, dtype=float)

            if seed_point.size == 3:
                seed_projected = np.delete(seed_point, axis)
            elif seed_point.size == 2:
                seed_projected = seed_point
            else:
                raise ValueError(
                    "Each seed point must contain 2 or 3 coordinates."
                )

            # Find nearest mesh point in the projected plane.
            projected_points = np.delete(self.points, axis, axis=1)

            distances = np.linalg.norm(
                projected_points - seed_projected,
                axis=1
            )

            seed_point_id = int(np.argmin(distances))

            incident_cells = point_to_cells.get(seed_point_id, [])

            # Find candidate faces belonging to incident cells.
            seed_candidates = [
                (cell_index, face_index)
                for cell_index in incident_cells
                if cell_index in cell_faces
                for face_index in range(len(cell_faces[cell_index]))
            ]

            if not seed_candidates:
                continue

            # Select the face closest to the original slicing plane.
            seed_cell, seed_face_index = min(
                seed_candidates,
                key=lambda key: abs(
                    cell_faces[key[0]][key[1]]["coordinate"] -
                    self.sliceCoordinate
                )
            )

            seed_face = (seed_cell, seed_face_index)

            seed_ids = cell_faces[seed_cell][seed_face_index]["ids"]
            seed_geometry = tuple(sorted(map(int, seed_ids)))

            # This seed belongs to a region already extracted.
            if seed_face in visited_faces or seed_geometry in visited_face_keys:
                continue

            # Grow the connected region.
            queue = deque([seed_face])

            visited_faces.add(seed_face)
            visited_face_keys.add(seed_geometry)

            region_faces = []

            while queue:

                current_cell, current_face_index = queue.popleft()
                current_face_key = (current_cell, current_face_index)

                region_faces.append(current_face_key)

                current_face = cell_faces[current_cell][current_face_index]

                # Find neighbouring faces through shared edges.
                neighbours = set()

                for edge in self.get_face_edges(current_face["ids"]):

                    for neighbour in edge_to_faces.get(edge, []):

                        if neighbour not in visited_faces:
                            neighbours.add(neighbour)

                # Select the closest face in each neighbouring cell.
                neighbour_cells = set(
                    cell_index for cell_index, _ in neighbours
                    if cell_index != current_cell
                )

                for neighbour_cell in neighbour_cells:

                    candidates = [
                        face_index
                        for cell_index, face_index in neighbours
                        if cell_index == neighbour_cell
                    ]

                    best_face_index = min(
                        candidates,
                        key=lambda i: abs(
                            cell_faces[neighbour_cell][i]["coordinate"] -
                            current_face["coordinate"]
                        )
                    )

                    neighbour_face = cell_faces[neighbour_cell][best_face_index]

                    normal_distance = abs(
                        neighbour_face["coordinate"] -
                        current_face["coordinate"]
                    )

                    if normal_distance > max_transition_distance:
                        continue

                    neighbour_key = (neighbour_cell, best_face_index)

                    if neighbour_key in visited_faces:
                        continue

                    geometry_key = tuple(
                        sorted(map(int, neighbour_face["ids"]))
                    )

                    # Avoid processing the same geometric face twice.
                    if geometry_key in visited_face_keys:
                        visited_faces.add(neighbour_key)
                        continue

                    visited_faces.add(neighbour_key)
                    visited_face_keys.add(geometry_key)

                    queue.append(neighbour_key)



            for cell_index, face_index in region_faces:

                face_ids = cell_faces[cell_index][face_index]["ids"]

                pts3D = self.points[face_ids]
                pts2D = np.delete(pts3D, axis, axis=1)

                pts2D = np.vstack((pts2D, pts2D[0]))

                polygons.append(pts2D)

        return polygons

    def create_collection(self, regionName, maxDistanceOffSlice=np.inf):
        if regionName not in self.names:
            raise ValueError(f"Unknown region '{regionName}', available region names:, self.names")
        """
        Extracts 2D line segments for cells near the slicing plane.

        Parameters
        ----------
        maxDistanceOffSlice : float, optional
            Maximum allowed distance from the slicing plane for including a cell.
            Cells farther than this are skipped. Smaller cells may be disproportionately
            excluded when this value is used.

        Returns
        -------
        polygons :
        list of np.ndarray
            List of 2D line segments representing the cell edges for plotting.
        """
        
        self.nCells = self.regions[regionName]["nCells"]
        self.points = self.regions[regionName]["points"]
        self.connectivity = self.regions[regionName]["connectivity"]
        self.offsets = self.regions[regionName]["offsets"]
        self.cellTypes = self.regions[regionName]["cellTypes"]
        self.faces = self.regions[regionName]["faces"]
        self.faceOffsets = self.regions[regionName]["faceOffsets"]
        self.sliceOrigin = self.regions[regionName]["sliceOrigin"]
        self.normalPlaneDirection = self.regions[regionName]["normalPlaneDirection"]

        if self.debug:
            self.colors = []

        # Build line segments for 2D top view
        self.sliceCoordinate =  self.sliceOrigin[self.normalPlaneDirection]

        points3DList = []
        for i in range(self.nCells):
            # Get cell-local connectivity (list of global point ids for this cell) 
            cell_start = self.offsets[i]
            cell_end = self.offsets[i+1]
            cellConnectivity = self.connectivity[cell_start:cell_end]
            cellPoints = self.points[cellConnectivity]

            cellSliceCoordinate = cellPoints[:, self.normalPlaneDirection]
            notInSlice = (cellSliceCoordinate > self.sliceCoordinate + maxDistanceOffSlice) | \
                    (cellSliceCoordinate < self.sliceCoordinate - maxDistanceOffSlice)

            if np.any(notInSlice):
                continue 

            points3DList.extend(self.generate_cell_lines(cellPoints, i))
        
        # Sort faces along normalPlaneDirection so that the near-to-far ordering is preserved.
        # unique_ragged() will then eliminate duplicate faces on the opposite side.
        # After deduplication, reverse the list so that rendering draws the nearest faces last.
        averageFaceHeight = np.array([np.average(face[:, self.normalPlaneDirection], axis=0) for face in points3DList])
        heightMapIndices = np.argsort(averageFaceHeight)
        if self.planeSide == 1:
            heightMapIndices = heightMapIndices[::-1]

        polygons = self.unique_ragged([
            np.delete(points3DList[i], self.normalPlaneDirection, axis=1)
            for i in heightMapIndices
        ])[::-1]

        return polygons

    def debug_plot(self):
        """Example function to visualize and debug the extracted VTU mesh slice."""
        self.debug = 1 # overwrite the debug option
        _, ax = plt.subplots(figsize=(10,10))
        for name in self.names:
            meshLines = self.create_collection(name)
            poly = PolyCollection(meshLines, closed=False, edgecolors=self.colors, facecolors='white', linewidths=0.5)
            ax.add_collection(poly, autolim=True)
            ax.autoscale(enable=True, tight=True)
            ax.set_aspect('equal', adjustable='box')
            plt.show()