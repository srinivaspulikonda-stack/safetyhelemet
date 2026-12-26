import api from './api';

export const detectionService = {
  async getModelStatus() {
    const { data } = await api.get('/detection/model-status');
    return data;
  },
  async detectImage(file) {
    const formData = new FormData();
    formData.append('file', file);
    const { data } = await api.post('/detection/image', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
      timeout: 60000,
    });
    return data;
  },
  async detectVideo(file, frameSkip = 2, onUploadProgress) {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('frame_skip', String(frameSkip));
    const { data } = await api.post('/detection/video', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
      timeout: 600000,
      onUploadProgress,
    });
    return data;
  },
  async detectLiveFrame(blob, sessionId, signal, cameraId) {
    const formData = new FormData();
    formData.append('file', blob, 'frame.jpg');
    formData.append('session_id', sessionId);
    if (cameraId) formData.append('camera_id', cameraId);
    const { data } = await api.post('/detection/live', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
      timeout: 15000,
      signal,
    });
    return data;
  },
  async resetLiveSession(sessionId) {
    const { data } = await api.post('/detection/live/reset', { session_id: sessionId });
    return data;
  },
  async getEvents(params) {
    const { data } = await api.get('/detection/events', { params });
    return data;
  },
  async getHistory(params) {
    const { data } = await api.get('/detection/history', { params });
    return data;
  },
  async getHistoryDetail(id) {
    const { data } = await api.get(`/detection/history/${id}`);
    return data;
  },
  async deleteHistoryRecord(id) {
    const { data } = await api.delete(`/detection/history/${id}`);
    return data;
  },
  async bulkDeleteHistory(ids) {
    const { data } = await api.post('/detection/history/bulk-delete', { ids });
    return data;
  },
  async clearHistory(params) {
    const { data } = await api.delete('/detection/history', { params });
    return data;
  },
};
